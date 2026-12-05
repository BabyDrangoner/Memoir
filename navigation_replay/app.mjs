import { failedCases } from './failure-filter.mjs';
import { LocalArchive } from './archive.mjs';
import { PlanPanel, registeredPlan } from './plan-panel.mjs';
import { Playback } from './playback.mjs';
import { models } from './models.mjs';
import { applyConnectivity } from './adapter.mjs';
import { demoEpisodes } from './demo.mjs';
import { icon } from './icons.mjs';

const $ = id => document.getElementById(id);
const splits = ['val_seen', 'val_unseen'];
const splitButtons = [...document.querySelectorAll('[data-split]')];
const plan = new PlanPanel($('map'));
const player = new Playback();
const options = new URLSearchParams(location.search);
const photoMode = options.get('view') === 'photo';
if (photoMode) {
  const { bindSceneView } = await import('./scene-view.mjs');
  bindSceneView(() => { if (player.playing) player.seek(player.index); });
}
let sourceVersion = 0;
let library, split, selected, lastFrame, imported, archive;
let selectionVersion = 0;
let listVersion = 0;
let failuresOnly = options.get('filter') === 'failed';
let failureSummary = null;
const failureLists = new WeakMap();

function collection(name, episodes) {
  return { name, episodes, bySplit: Object.fromEntries(splits.map(key =>
    [key, episodes.filter(episode => episode.split === key)])) };
}
const demo = collection('合成示例', demoEpisodes);
document.querySelectorAll('[data-icon]').forEach(el => { el.innerHTML = icon(el.dataset.icon); });
$('model').replaceChildren(...models.map(m => new Option(m.label, m.id)));
$('model-label').hidden = models.length === 1;

function activate(data, preferred = split, start) {
  sourceVersion++;
  library = data;
  split = data.bySplit[preferred]?.length ? preferred : splits.find(key => data.bySplit[key]?.length);
  $('source').textContent = data.name;
  splitButtons.forEach(button => {
    button.setAttribute('aria-pressed', String(split === button.dataset.split));
    button.disabled = data.splits ? !data.splits.includes(button.dataset.split) : !data.bySplit[button.dataset.split].length;
  });
  return updateEpisodeList(start);
}

function showNotice(message, { retry = false, clear = false } = {}) {
  $('workspace').hidden = true;
  $('case-notice').hidden = false;
  $('case-message').textContent = message;
  $('retry-filter').hidden = !retry;
  $('clear-filter').hidden = !clear;
  $('episodes').disabled = true;
  $('episodes').replaceChildren(new Option(message, ''));
}

async function updateEpisodeList(start) {
  const version = ++listVersion;
  const episodes = library.bySplit[split];
  const previous = selected;
  const oldFrame = player.index;
  player.stopClock();
  selectionVersion++;
  $('failure-toggle').setAttribute('aria-pressed', String(failuresOnly));
  failureSummary = null;
  let indices;
  if (failuresOnly) {
    showNotice('正在筛选失败轨迹…');
    $('status').textContent = sourceStatus();
    try {
      let pending = failureLists.get(episodes);
      if (!pending) {
        pending = failedCases(episodes, library === archive ? archive : undefined)
          .catch(error => { failureLists.delete(episodes); throw error; });
        failureLists.set(episodes, pending);
      }
      const summary = await pending;
      if (version !== listVersion) return;
      failureSummary = summary;
      indices = summary.indices;
    } catch (error) {
      if (version !== listVersion) return;
      showNotice('无法完成筛选 · ' + error.message, { retry: true, clear: true });
      return;
    }
    if (indices.length === 0) {
      showNotice(failureSummary.unknown ? '没有可确认的失败轨迹' : '这个验证集没有失败轨迹', { clear: true });
      $('status').textContent = sourceStatus();
      return;
    }
  } else {
    indices = episodes.map((_, index) => index);
  }

  $('episodes').replaceChildren(...indices.map(index => {
    const ep = episodes[index];
    const label = ep.title || [ep.id, ep.tour && ('T' + ep.tour + ' · R' + ep.round), ep.robot && ('#' + ep.robot)].filter(Boolean).join(' · ');
    return new Option(label, index);
  }));
  $('episodes').disabled = false;
  $('case-notice').hidden = true;
  $('workspace').hidden = false;
  const requested = start?.id ? indices.find(i => episodes[i].id === start.id) : undefined;
  const previousIndex = episodes.indexOf(previous);
  const index = requested ?? (indices.includes(previousIndex) ? previousIndex : indices[0]);
  selectEpisode(index);
  if ((!start?.id || requested !== undefined) && Number.isInteger(start?.frame) && start.frame > 1) player.seek(start.frame - 1);
  else if (!start?.id && previousIndex === index && oldFrame > 0) player.seek(oldFrame);
  else if (start?.id && requested === undefined && !failuresOnly) $('status').textContent = '此验证集没有轨迹 ' + start.id;
}

function setFailureFilter(enabled) {
  failuresOnly = enabled;
  const url = new URL(location.href);
  if (enabled) url.searchParams.set('filter', 'failed');
  else url.searchParams.delete('filter');
  history.replaceState(null, '', url);
  return updateEpisodeList();
}
$('failure-toggle').onclick = () => setFailureFilter(!failuresOnly);
$('clear-filter').onclick = () => setFailureFilter(false);
$('retry-filter').onclick = () => updateEpisodeList();

function frameRow(step, index) {
  const li = document.createElement('li');
  const button = document.createElement('button');
  button.className = 'frame';
  button.dataset.index = index;
  button.title = step.viewpoint;
  const number = document.createElement('span');
  number.className = 'step-number';
  number.textContent = String(index + 1).padStart(2, '0');
  const label = document.createElement('span');
  label.className = 'step-text' + (step.label ? '' : ' raw');
  label.textContent = step.label || step.viewpoint;
  const tag = document.createElement('span');
  tag.className = 'step-tag';
  if (index === 0) tag.textContent = '起点';
  else if (index === selected.steps.length - 1) tag.textContent = '停点';
  button.append(number, label, tag);
  li.append(button);
  return li;
}

function sourceStatus() {
  const total = library.bySplit[split].length;
  const parts = [library.name, split];
  parts.push(failureSummary ? '失败 ' + failureSummary.indices.length + ' / ' + total + ' 条' : total + ' 条轨迹');
  if (failureSummary?.unknown) parts.push(failureSummary.unknown + ' 条无法判定');
  return parts.join('  ·  ');
}

async function selectEpisode(index) {
  const version = ++selectionVersion;
  selected = library.bySplit[split][index];
  const ep = selected;
  $('episodes').value = String(index);
  $('instruction').textContent = ep.instruction || '这条记录未附导航指令。';
  $('instruction').classList.toggle('absent', !ep.instruction);
  $('scan').textContent = ep.scan;
  $('episode-id').textContent = ep.id;
  $('length').textContent = ep.steps.length + ' 帧';
  $('frames').replaceChildren(...ep.steps.map(frameRow));
  $('frames').scrollTop = 0;
  lastFrame = null;
  $('progress').max = Math.max(1, ep.steps.length - 1);
  plan.setEpisode(ep);
  player.load(ep);
  $('status').textContent = sourceStatus();
  if (ep.source === 'synthetic') return;
  const geometry = library === archive && !ep.graph ? archive.locate(ep, { cameras: photoMode }) : ep;
  const [graph, registered] = await Promise.allSettled([geometry, registeredPlan(ep.scan)]);
  if (version !== selectionVersion) return;
  if (graph.status === 'fulfilled' && graph.value) Object.assign(ep, graph.value);
  if (registered.status === 'fulfilled' && registered.value) ep.registeredPlan = registered.value;
  plan.setEpisode(ep);
  player.emit();
  if (graph.status === 'rejected') $('status').textContent = '场景连接图读取失败 · ' + graph.reason.message;
  else if (registered.status === 'rejected') $('status').textContent = '楼层图读取失败 · 正在显示视点示意';
}

player.addEventListener('change', () => {
  const { index, last, playing } = player;
  plan.setStep(index);
  const row = $('frames').children[index]?.firstElementChild;
  if (row && row !== lastFrame) {
    lastFrame?.removeAttribute('aria-current');
    row.setAttribute('aria-current', 'step');
    const box = $('frames').getBoundingClientRect();
    const rect = row.getBoundingClientRect();
    if (rect.top < box.top) $('frames').scrollTop -= box.top - rect.top;
    if (rect.bottom > box.bottom) $('frames').scrollTop += rect.bottom - box.bottom;
    lastFrame = row;
  }
  $('progress').value = index;
  $('progress').style.setProperty('--progress', (last ? index / last * 100 : 0) + '%');
  $('progress').setAttribute('aria-valuetext', '第 ' + (index + 1) + ' 帧，共 ' + (last + 1) + ' 帧');
  $('progress').disabled = !last;
  $('counter').innerHTML = '<b>' + String(index + 1).padStart(2, '0') + '</b> / ' + String(last + 1).padStart(2, '0');
  $('play').firstElementChild.innerHTML = icon(playing ? 'pause' : 'play');
  $('play').lastElementChild.textContent = playing ? '暂停' : index === last && last ? '重播' : '播放';
  $('play').disabled = !last;
  $('prev').disabled = index === 0;
  $('next').disabled = index === last;
  document.dispatchEvent(new CustomEvent('replay:frame', { detail: { episode: selected, index, step: selected.steps[index], playing } }));
});
$('episodes').onchange = e => selectEpisode(Number(e.target.value));
for (const button of splitButtons) button.onclick = async () => {
  if (button.dataset.split === split) {
    sourceVersion++;
    $('episodes').disabled = $('workspace').hidden;
    $('status').textContent = sourceStatus();
    return;
  }
  if (library === archive) {
    try { await openArchive(button.dataset.split); }
    catch (error) { $('status').textContent = '未能打开归档 · ' + error.message; }
  } else activate(library, button.dataset.split);
};
$('frames').onclick = e => {
  const button = e.target.closest('.frame');
  if (button) player.seek(Number(button.dataset.index));
};
$('prev').onclick = () => player.seek(player.index - 1);
$('next').onclick = () => player.seek(player.index + 1);
$('play').onclick = () => player.toggle();
$('jump-stop').onclick = () => {
  plan.map.setFloor(null);
  player.seek(player.last);
};
$('progress').oninput = e => player.seek(Number(e.target.value));
$('speed').onchange = e => player.setSpeed(Number(e.target.value));
$('fit').onclick = () => plan.map.fit();
$('enlarge').onclick = () => plan.map.zoom(1.25);
$('shrink').onclick = () => plan.map.zoom(1 / 1.25);
document.addEventListener('keydown', e => {
  if ($('workspace').hidden || $('import-dialog').open || e.altKey || e.metaKey || e.ctrlKey || e.target.closest('input,select,textarea,[contenteditable]')) return;
  if (e.key === 'ArrowLeft') player.seek(player.index - 1);
  else if (e.key === 'ArrowRight') player.seek(player.index + 1);
  else if (e.code === 'Space' && !e.target.closest('button')) player.toggle();
  else return;
  e.preventDefault();
});

let discovery;
async function discoverArchive() {
  if (!discovery) discovery = LocalArchive.discover().catch(error => {
    discovery = null;
    throw error;
  });
  return discovery;
}

async function openArchive(preferred, start) {
  const request = ++sourceVersion;
  if (player.playing) player.seek(player.index);
  archive = await discoverArchive();
  if (!archive) throw new Error('启动服务时请指定预测目录。');
  const key = archive.splits.includes(preferred) ? preferred : archive.splits[0];
  if (request !== sourceVersion) return false;
  $('status').textContent = '正在读取 ' + key + '…';
  $('episodes').disabled = true;
  try { await archive.loadSplit(key); }
  finally { if (request === sourceVersion) $('episodes').disabled = $('workspace').hidden; }
  if (request !== sourceVersion) return false;
  activate(archive, key, start);
  return true;
}

$('import-dialog').addEventListener('close', () => {
  sourceVersion++;
  $('episodes').disabled = $('workspace').hidden;
  $('status').textContent = sourceStatus();
});
$('open-import').onclick = async () => {
  if (player.playing) player.seek(player.index);
  $('fallback').value = split;
  $('import-message').textContent = '';
  $('show-demo').hidden = library === demo;
  $('show-imports').hidden = !imported || library === imported;
  sourceVersion++;
  $('import-dialog').showModal();
  try { $('show-archive').hidden = library === archive || !await discoverArchive(); }
  catch { $('show-archive').hidden = true; }
};
$('show-demo').onclick = () => { activate(demo); $('import-dialog').close(); };
$('show-imports').onclick = () => { activate(imported); $('import-dialog').close(); };
$('show-archive').onclick = async () => {
  $('import-message').textContent = '正在读取归档…';
  try { if (await openArchive(split)) $('import-dialog').close(); }
  catch (error) { $('import-message').textContent = error.message; }
};

$('files').onchange = async e => {
  const files = [...e.target.files];
  if (!files.length) return;
  const request = ++sourceVersion;
  const fallback = $('fallback').value;
  const decode = models.find(m => m.id === $('model').value).decode;
  $('import-message').textContent = '正在读取文件…';
  $('files').disabled = true;
  try {
    const predictions = [], graphs = [];
    const replaced = new Set();
    for (const file of files) {
      try {
        const data = JSON.parse(await file.text());
        const m = file.name.match(/^(.+)_connectivity\.json$/i);
        if (m) graphs.push({ scan: m[1], data });
        else {
          const batch = decode(data, { filename: file.name, split: fallback });
          const present = new Set(batch.map(episode => episode.split));
          for (const key of present) {
            if (replaced.has(key)) throw new Error(key + ' 有多个预测文件，请选择一个版本。');
            replaced.add(key);
          }
          for (const episode of batch) predictions.push(episode);
        }
      } catch (error) { throw new Error(file.name + ' · ' + error.message); }
    }
    // A split is replaced as a unit, so importing an updated run does not
    // silently append another copy of all its episodes.
    const base = !predictions.length && library !== demo ? library : imported;
    let episodes = [...(base?.episodes ?? []).filter(ep => !replaced.has(ep.split)), ...predictions];
    if (!episodes.length) throw new Error('请先选择轨迹 JSON，或和连接图一起导入。');
    for (const { scan, data } of graphs) episodes = applyConnectivity(episodes, data, scan);
    if (request !== sourceVersion || !$('import-dialog').open) return;
    imported = collection('导入数据', episodes);
    activate(imported, predictions[0]?.split ?? split);
    $('import-dialog').close();
  } catch (error) {
    $('import-message').textContent = error.message;
  } finally { $('files').value = ''; $('files').disabled = false; }
};

activate(demo, options.get('split') ?? 'val_seen');
const requestedSource = options.get('source');
if (requestedSource !== 'demo') {
  const initialVersion = sourceVersion;
  try {
    const available = requestedSource === 'archive' || await discoverArchive();
    if (available && initialVersion === sourceVersion) {
      await openArchive(options.get('split'), { id: options.get('episode'), frame: Number(options.get('frame')) });
    }
  } catch (error) { $('status').textContent = '未能打开归档 · ' + error.message; }
}
