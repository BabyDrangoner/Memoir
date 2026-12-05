import { hasXY, layoutEpisode, localFootprint, registeredLayout } from './floor-layout.mjs';

const NS = 'http://www.w3.org/2000/svg';
const ink = {
  paper: '#f4f4eb', grid: '#c8cec1', wall: '#9aa68e', wallCore: '#e2e6d7',
  room: ['#e9eddf', '#e3e8d9', '#edf0e6'], label: '#637261', graph: '#98a793',
  future: '#94682f', visited: '#28483f', reference: '#597c91', goal: '#466e86',
  stop: '#825631', start: '#53725a'
};

function add(parent, name, attrs = {}, text) {
  const el = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  if (text !== undefined) el.textContent = text;
  parent.append(el);
  return el;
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
  const margin = Math.min(68, width * 0.20, height * 0.22);
  const w = right - left, h = top - bottom;
  const scale = Math.min(w ? (width - 2 * margin) / w : Infinity, h ? (height - 2 * margin) / h : Infinity);
  const s = Number.isFinite(scale) ? scale : 1;
  return ([x, y]) => [(x - left - w / 2) * s + width / 2, (top - y - h / 2) * s + height / 2];
}

function routePath(points) {
  let move = true;
  const commands = [];
  for (const point of points) {
    if (point) commands.push((move ? 'M' : 'L') + point[0] + ' ' + point[1]);
    move = !point;
  }
  return commands.join(' ');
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
    this.requestedFloor = null;
    this.failedPlans = new Set();
    this.index = 0;
    this.scale = 1;
    this.offset = [0, 0];
    this.draw();
  }

  setFloor(level) {
    if (level !== null) level = String(level);
    if ((level !== null && !this.levels?.includes(level)) || level === this.requestedFloor) return;
    this.requestedFloor = level;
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
    this.placeMarkers();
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
    const survey = registeredLayout(episode, this.requestedFloor, this.index, this.failedPlans);
    const layout = layoutEpisode(episode, width / height);
    const { positions, reference } = survey ?? layout;
    const { nodes } = layout;
    this.mode = survey ? 'spatial' : layout.mode;
    this.levels = survey?.levels ?? [];
    this.activeFloor = survey?.activeFloor ?? null;
    this.nodes = nodes;
    const plan = !survey && this.mode === 'spatial' ? episode.floorplan : null;
    const rooms = (plan?.rooms ?? []).filter(room => room.polygon?.length >= 3 && room.polygon.every(hasXY));
    const walls = (plan?.walls ?? []).filter(wall => wall?.length === 2 && wall.every(hasXY));
    const framing = positions.concat(reference, rooms.flatMap(room => room.polygon), walls.flat()).filter(Boolean);
    this.backdrop = survey ? 'survey' : this.mode === 'schematic' ? 'schematic' : rooms.length || walls.length ? 'plan' :
      episode.graph?.edges?.length ? 'estimated' : 'points';
    if (this.backdrop === 'estimated') {
      const used = new Set([...episode.steps.map(step => step.viewpoint), ...(episode.reference ?? [])]);
      for (const [a, b] of episode.graph.edges) {
        if (used.has(a) && hasXY(nodes.get(b))) framing.push(nodes.get(b));
        if (used.has(b) && hasXY(nodes.get(a))) framing.push(nodes.get(a));
      }
    }
    if (survey) {
      // Keep a useful part of the actual plan around a single visit. Empty
      // levels fit the whole surveyed image when selected manually.
      const { width: iw, height: ih } = survey.image;
      if (!framing.length) framing.push([0,0], [iw,-ih]);
      else {
        const box = extent(framing);
        const span = Math.max(box.right-box.left, box.top-box.bottom);
        const pad = span ? Math.max(Math.max(iw,ih)*0.02, span*0.10) : Math.max(iw,ih)*0.08;
        framing.push([box.left-pad, box.bottom-pad], [box.right+pad, box.top+pad]);
      }
    }
    this.project = makeProjection(framing, width, height);
    const projectVisible = point => point ? this.project(point) : null;
    this.points = positions.map(projectVisible);
    this.referencePoints = reference.map(projectVisible);
    this.floor = add(this.scene, 'g', { 'data-layer': 'context' });
    this.lastAnchor = null;
    if (survey) {
      const {url, width: iw, height: ih} = survey.image;
      const [x,y] = this.project([0,0]), [r,b] = this.project([iw,-ih]);
      // WAY orthographic images use black for their empty background. Key
      // near-black pixels into the paper, preserving the registered geometry.
      const key = add(defs, 'filter', { id: this.id+'-paper', 'color-interpolation-filters':'sRGB',
        x:'0%', y:'0%', width:'100%', height:'100%' });
      add(key,'feColorMatrix',{type:'matrix',values:
        '1 0 0 0 0  0 1 0 0 0  0 0 1 0 0  7 7 7 0 -0.03'});
      add(key,'feColorMatrix',{type:'saturate',values:'0.5'});
      // Mix the photograph towards the paper colour, keeping its furnishings
      // visible under the higher-contrast trajectory strokes.
      add(key,'feColorMatrix',{type:'matrix',values:
        '0.78 0 0 0 0.21  0 0.78 0 0 0.21  0 0 0.78 0 0.20  0 0 0 1 0'});
      const image = add(this.floor,'image',{x,y,width:r-x,height:b-y,preserveAspectRatio:'none',
        filter:'url(#'+this.id+'-paper)'});

      image.addEventListener('error', () => {
        if (!image.isConnected || this.episode !== episode) return;
        this.failedPlans.add(url);
        this.requestedFloor = null;
        this.fit();
        this.draw();
      }, {once:true});
      image.setAttribute('href', url);
    }
    this.drawRooms(rooms, walls, plan?.fixtures ?? [], this.project);
    if (!survey && this.backdrop !== 'estimated') {
      const links = (episode.graph?.edges ?? []).filter(([a,b]) => hasXY(nodes.get(a)) && hasXY(nodes.get(b)));
      const d = links.map(pair => routePath(pair.map(id => this.project(nodes.get(id))))).join(' ');
      add(this.scene, 'path', { d, fill: 'none', stroke: ink.graph, 'stroke-width': 1, opacity: 0.55 });
    }

    const line = { fill: 'none', 'stroke-linejoin': 'round', 'stroke-linecap': 'round',
      'vector-effect': 'non-scaling-stroke' };
    if (survey) {
      add(this.scene,'path',{...line, d:routePath(this.points), stroke:'#fffdf5', 'stroke-width':5.8, opacity:0.85});
      add(this.scene,'path',{...line,d:routePath(this.referencePoints),stroke:'#fffdf5','stroke-width':4.4,opacity:0.7});
    }
    const guideStyle = { ...line, stroke: ink.reference, 'stroke-width': 2.5, 'stroke-dasharray': '8 5' };
    add(this.scene, 'path', { ...guideStyle, d: routePath(this.referencePoints), 'data-layer': 'reference' });
    this.sharedGuide = add(this.scene, 'path', { ...guideStyle, 'data-layer': 'shared-reference' });
    this.guideScale = null;
    this.predictedEdges = new Map();
    for (let i = 1; i < episode.steps.length; i++) {
      const a = episode.steps[i-1].viewpoint, b = episode.steps[i].viewpoint;
      for (const [u,v] of [[a,b], [b,a]]) {
        if (!this.predictedEdges.has(u)) this.predictedEdges.set(u, new Set());
        this.predictedEdges.get(u).add(v);
      }
    }
    this.remaining = add(this.scene, 'path', { ...line, stroke: ink.future, 'stroke-width': 2.7,
      'stroke-dasharray': '2 4', 'data-layer': 'future' });
    this.travel = add(this.scene, 'path', { ...line, stroke: ink.visited, 'stroke-width': 3.2, 'data-layer': 'actual' });

    const seen = new Set();
    this.points.forEach((point, i) => {
      const id = episode.steps[i].viewpoint;
      if (!point || seen.has(id)) return;
      seen.add(id);
      const dot = circle(this.scene, point, 2.8, { fill: ink.paper, stroke: ink.visited, 'stroke-width': 1.3 });
      add(dot, 'title', {}, id);
    });
    this.markers = add(svg, 'g', { 'data-layer': 'markers' });
    this.transform();
    this.setStep(this.index);
    this.svg.dispatchEvent(new Event('mapviewchange'));
  }

  drawFootprint() {
    const step = this.episode.steps[this.index];
    if (this.backdrop !== 'estimated' || this.lastAnchor === step.viewpoint) return;
    this.lastAnchor = step.viewpoint;
    this.floor.replaceChildren();
    const local = localFootprint(this.nodes, this.episode.graph.edges, step.viewpoint);
    const p = this.project;
    const paths = local.segments.map(edge => routePath(edge.map(p))).join(' ');
    const faces = local.triangles.map(triangle => routePath(triangle.map(p)) + 'Z').join(' ');
    const [cx] = p([0,0]), [mx] = p([1,0]);
    // A schematic corridor band 0.9 m wide; it encodes proximity to accessible
    // connections, not measured corridor width. Two passes outline their union.
    const band = Math.max(4, Math.min(40, (mx - cx)*0.9));
    for (const [color, stroke] of [['#bcc8b5', band + 2.3], ['#dfe6d5', band]]) {
      const brush = { stroke: color, 'stroke-width': stroke, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' };
      add(this.floor, 'path', { ...brush, d: faces, fill: color });
      add(this.floor, 'path', { ...brush, d: paths, fill: 'none' });
      for (const id of local.ids) circle(this.floor, p(this.nodes.get(id)), stroke/2, { fill: color });
    }
    add(this.floor, 'path', { d: paths, fill: 'none', stroke: '#b6c3af', 'stroke-width': 0.85 });
    for (const id of local.ids) circle(this.floor, p(this.nodes.get(id)), 1.8, { fill: '#9baa94' });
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
        fill: '#dce3d3', stroke: '#a2b09b', 'stroke-width': 1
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
    if (this.backdrop === 'survey' && this.requestedFloor === null) {
      const current = this.episode.steps[this.index].viewpoint;
      if (this.activeFloor !== String(this.episode.registeredPlan.nodes[current].floor)) {
        this.scale = 1;
        this.offset = [0, 0];
        this.draw();
        return;
      }
    }
    this.drawFootprint();
    this.travel.setAttribute('d', routePath(this.points.slice(0, this.index + 1)));
    this.remaining.setAttribute('d', routePath(this.points.slice(this.index)));
    this.placeMarkers();
    const step = this.episode.steps[this.index];
    this.svg.setAttribute('aria-label', (this.mode === 'spatial' ? '导航平面图' : '视点拓扑示意') +
      '，第 ' + (this.index + 1) + ' 个位置，共 ' + this.points.length + ' 个，' + step.viewpoint);
  }

  placeMarkers() {
    if (!this.markers) return;
    const scale = this.scale;
    if (scale !== this.guideScale) {
      this.guideScale = scale;
      // The reference centreline always uses the source coordinates. Add a
      // parallel dashed rail only on edges that the prediction also traverses.
      const guide = [];
      for (let i = 1; i < this.referencePoints.length; i++) {
        const a = this.referencePoints[i-1], b = this.referencePoints[i];
        const from = this.episode.reference[i-1], to = this.episode.reference[i];
        if (!a || !b || !this.predictedEdges.get(from)?.has(to)) { guide.push(null); continue; }
        const dx = b[0]-a[0], dy = b[1]-a[1], length = Math.hypot(dx,dy);
        if (!length) continue;
        const off = 5.5/(length*scale);
        guide.push([a[0]-dy*off,a[1]+dx*off], [b[0]-dy*off,b[1]+dx*off]);
      }
      this.sharedGuide.setAttribute('d', routePath(guide));
    }
    const screen = point => point.map((v,i) => v*scale + this.offset[i]);
    const markers = this.markers;
    markers.replaceChildren();
    const last = this.points.length-1;
    const defs = [
      ['起点', this.points[0], 'start', ink.start, this.episode.steps[0].viewpoint],
      ['停点', this.points[last], 'stop', ink.stop, this.episode.steps[last].viewpoint],
    ];
    if (this.referencePoints.length) defs.push(['目标', this.referencePoints.at(-1), 'goal', ink.goal, this.episode.reference.at(-1)]);
    const current = this.points[this.index] && screen(this.points[this.index]);
    const labels = [];
    const corners = { start: [[-1,-1],[-1,1],[1,-1],[1,1]],
      stop: [[1,1],[-1,1],[1,-1],[-1,-1]], goal: [[1,-1],[-1,-1],[1,1],[-1,1]] };
    for (const [label, point, kind, color, id] of defs) {
      if (!point) continue;
      const [x,y] = screen(point);
      const options = corners[kind].map(([sx,sy]) => [x + sx*34, y + sy*20]);
      // Keep collocated stop/goal/start callouts and current marker distinct.
      const [lx,ly] = options.find(([a,b]) => a >= 23 && b >= 11 && a < this.width-23 && b < this.height-11 &&
        (!current || Math.abs(a-current[0]) > 31 || Math.abs(b-current[1]) > 14) &&
        !labels.some(([u,v]) => Math.abs(a-u)<47 && Math.abs(b-v)<22)) ?? options[0];
      labels.push([lx,ly]);
      const group = add(markers, 'g', { 'data-marker': kind, 'aria-label': label + ' · ' + id });
      add(group, 'title', {}, label + ' · ' + id);
      add(group, 'path', { d: routePath([[x,y],[lx,ly]]), fill:'none', stroke:color, 'stroke-width':1 });
      if (kind === 'stop') {
        add(group, 'rect', { x:x-3.8, y:y-3.8, width:7.6, height:7.6, fill:ink.paper, stroke:color, 'stroke-width':1.8 });
      } else if (kind === 'goal') {
        add(group, 'path', { d:'M'+x+' '+y+'v-12l7 2-7 3', fill:color, stroke:color, 'stroke-width':1.3 });
      } else {
        circle(group,[x,y],3.7,{ fill:ink.paper,stroke:color,'stroke-width':1.8 });
      }
      add(group, 'rect', { x:lx-23,y:ly-10,width:46,height:20,rx:4,fill:ink.paper,stroke:color,'stroke-opacity':0.5 });
      const ix = lx - 13;
      if (kind === 'goal') {
        add(group, 'path', { d: 'M'+(ix-2)+' '+(ly+6)+'v-12l8 2.5-8 3', fill:color,stroke:color,'stroke-width':1.2 });
      } else if (kind === 'stop') {
        add(group, 'rect', { x:ix-3.5,y:ly-3.5,width:7,height:7, fill:'none',stroke:color,'stroke-width':1.8 });
      } else {
        circle(group,[ix,ly],3.6,{ fill:'none',stroke:color,'stroke-width':1.8 });
      }
      add(group, 'text', { x:lx-4,y:ly+3.6,'font-size':10,'font-family':'system-ui,sans-serif',fill:color },label);
    }
    if (!current) return;
    const pin = add(markers, 'g', { 'data-marker':'current', 'aria-label':'当前视点' });
    circle(pin,current,10,{fill:ink.visited,'fill-opacity':0.12,stroke:ink.visited,'stroke-width':1});
    circle(pin,current,5.6,{fill:ink.paper,stroke:ink.visited,'stroke-width':2.3});
    circle(pin,current,2.15,{fill:ink.visited});
    add(pin,'title',{},'当前 · '+this.episode.steps[this.index].viewpoint);
  }
}
