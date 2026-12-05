import { assessArrival } from './arrival.mjs';
import { ReplayMap } from './map.mjs';

const el = id => document.getElementById(id);
function metres(distance) {
  if (!Number.isFinite(distance)) return '—';
  if (distance > 2.995 && distance < 3) return '< 3.00 m';
  return distance.toFixed(2) + ' m';
}

export class PlanPanel {
  constructor(svg) {
    this.map = new ReplayMap(svg);
    this.floors = el('floor-choice');
    this.floors.onchange = () => this.map.setFloor(this.floors.value || null);
    svg.addEventListener('mapviewchange', () => this.updateFloor());
  }

  setEpisode(episode) {
    this.episode = episode;
    this.arrival = assessArrival(episode);
    const { goal, exact, success, finalDistance } = this.arrival;
    this.floors.replaceChildren();
    this.map.setEpisode(!this.arrival.goal && episode.reference ? { ...episode, reference: [] } : episode);
    this.updateFloor();
    el('scene').textContent = episode.scene ? episode.scene + ' · 俯视格局' : '俯视格局';
    el('stop-distance').textContent = metres(finalDistance);
    el('stop-distance').title = '最终停点 ' + episode.steps.at(-1).viewpoint;
    const verdict = el('verdict');
    if (exact) verdict.textContent = '停在目标视点';
    else if (success === true) verdict.textContent = '进入目标范围';
    else if (success === false) verdict.textContent = '未到达目标';
    else verdict.textContent = goal ? '距离未知' : '缺少参考目标';
    verdict.dataset.state = success == null ? 'unknown' : success ? 'success' : 'failed';
    verdict.title = goal ? '参考目标 ' + goal : '';
    el('reference-key').hidden = !goal;
    el('arrival-rule').textContent = goal && finalDistance == null
      ? '需要连通的场景图计算停点距离。' : '沿可通行路径，小于 3 米计为到达。';
  }

  updateFloor() {
    if (!this.episode) return;
    const map = this.map;
    const registered = map.backdrop === 'survey';
    const levelIds = registered ? map.levels.map(String) : [];
    const nodes = this.episode.registeredPlan?.nodes;
    const stopFloor = nodes?.[this.arrival.stop]?.floor;
    const goalFloor = nodes?.[this.arrival.goal]?.floor;
    if (levelIds.join(',') !== this.floors.dataset.levels || !this.floors.options.length) {
      const choices = levelIds.map(id => {
        const marks = [];
        if (id === stopFloor) marks.push('停点');
        if (id === goalFloor) marks.push('目标');
        const suffix = marks.length ? ' · ' + marks.join('/') : '';
        return new Option('层 ' + id + suffix, id);
      });
      this.floors.replaceChildren(new Option('随轨迹切层', ''), ...choices);
      this.floors.dataset.levels = levelIds.join(',');
    }
    this.floors.value = map.requestedFloor ?? '';
    this.floors.hidden = levelIds.length < 2;
    const source = { survey: 'WAY 楼层图', estimated: '连通图推绘 · 通行区域示意', plan: '手绘示例', points: '视点平面投影', schematic: '视点拓扑示意' };
    el('mode').textContent = registered ? 'WAY 楼层图 · 层 ' + map.activeFloor : source[map.backdrop] || '俯视示意';
    const note = el('floor-note');
    note.replaceChildren();
    if (!registered) return;
    const labels = new Map();
    for (const [level, label] of [[stopFloor, '停点'], [goalFloor, '目标']]) {
      if (level == null || level === map.activeFloor) continue;
      labels.set(level, [...(labels.get(level) ?? []), label]);
    }
    for (const [level, labelsOnFloor] of labels) {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = labelsOnFloor.join('/') + '在层 ' + level + ' ↗';
      button.title = '查看层 ' + level;
      button.onclick = () => map.setFloor(level);
      note.append(button);
    }
  }

  setStep(index) {
    this.map.setStep(index);
    const step = this.episode.steps[index];
    el('current-distance').textContent = metres(this.arrival.distances.get(step.viewpoint));
  }
}

const plans = new Map();
export function registeredPlan(scan) {
  if (!plans.has(scan)) {
    const url = '/floorplans/' + encodeURIComponent(scan) + '/index.json';
    plans.set(scan, fetch(url).then(response => {
      if (response.status === 404) return null;
      if (!response.ok) throw new Error('无法读取楼层配准');
      return response.json();
    }).catch(error => {
      plans.delete(scan);
      throw error;
    }));
  }
  return plans.get(scan);
}
