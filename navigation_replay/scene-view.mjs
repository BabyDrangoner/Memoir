import { LocalImages } from './local-images.mjs';
import { Panorama } from './panorama.mjs';

// The scene and map receive the same frame event. An episode may visit the same
// viewpoint several times, each with a different arrival direction.
export function bindSceneView(pause) {
  const el = id => document.getElementById(id);
  const panel = el('photo-panel');
  const image = el('photo-image');
  const canvas = el('photo-panorama');
  const folder = el('photo-files');
  const files = new LocalImages();
  const manifests = new Map();
  let panorama, frame, request, folderScan;

  function state(kind, mode, message = '') {
    panel.dataset.kind = kind;
    el('photo-mode').textContent = mode;
    image.hidden = kind !== 'image';
    canvas.hidden = kind !== 'panorama';
    el('photo-reset').hidden = kind !== 'panorama';
    el('photo-fullscreen').disabled = !document.fullscreenElement && !['image', 'panorama'].includes(kind);
    el('photo-placeholder').hidden = !message;
    el('photo-message').textContent = message;
    el('photo-key').hidden = kind !== 'missing';
    if (kind === 'missing') el('photo-key').textContent = frame.episode.scan + ' / ' + frame.step.viewpoint;
  }

  async function manifest(scan, viewpoint, signal) {
    const url = '/panoramas/' + [scan, viewpoint].map(encodeURIComponent).join('/') + '/index.json';
    if (manifests.has(url)) return manifests.get(url);
    const response = await fetch(url, { signal });
    if (!response.ok && response.status !== 404) throw new Error('无法读取视点图像清单');
    const asset = response.status === 404 ? null : await response.json();
    if (manifests.size >= 256) manifests.delete(manifests.keys().next().value);
    manifests.set(url, asset);
    return asset;
  }

  async function show(detail, force = false) {
    if (!force && frame?.episode === detail.episode && frame.step === detail.step && frame.index === detail.index) return;
    frame = detail;
    const { episode, step, index } = detail;
    request?.abort();
    const current = new AbortController();
    request = current;
    panorama?.clear();
    image.removeAttribute('src');
    panel.hidden = episode.source === 'synthetic';
    el('visuals').classList.toggle('with-photo', !panel.hidden);
    if (panel.hidden) {
      files.release();
      return;
    }
    state('loading', '', '正在读取实景…');
    try {
      const asset = files.asset(episode.scan, step.viewpoint) ||
        await manifest(episode.scan, step.viewpoint, current.signal);
      if (current.signal.aborted) return;
      if (!asset || asset.missing) {
        state('missing', '', '此视点缺少实景图像');
      } else if (asset.image) {
        image.alt = episode.scan + ' · 第 ' + (index + 1) + ' 帧 · ' + step.viewpoint;
        image.src = asset.image;
        await image.decode();
        if (current.signal.aborted) return;
        state('image', '固定视角照片');
      } else {
        if (!panorama) panorama = new Panorama(canvas);
        // World-space headings require the camera-to-world rotation for this
        // particular panorama. Without it, show the photographer's front face.
        const camera = step.pose ? step.camera : null;
        await panorama.show(asset, { ...camera, pose: step.pose });
        if (current.signal.aborted) return;
        let mode = camera ? '全景 · 重建朝向' : '全景 · 自由视角';
        if (camera?.terminalUnconfirmed) mode = '全景 · 末帧方向推算';
        if (step.transit) mode = '全景 · 途经视点';
        state('panorama', mode);
      }
    } catch (error) {
      if (current.signal.aborted) return;
      state('error', '', '图像读取失败 · ' + error.message);
    }
  }

  document.addEventListener('replay:frame', event => { void show(event.detail); });
  folder.addEventListener('click', () => {
    pause();
    folderScan = frame?.episode.scan;
  });
  folder.addEventListener('change', () => {
    if (!folder.files.length || !frame) return;
    try {
      files.attach(folder.files, folderScan || frame.episode.scan);
      void show(frame, true);
    } catch (error) {
      // Keep the current scene binding usable after a rejected folder.
      el('photo-message').textContent = error.message;
      el('photo-placeholder').hidden = false;
    } finally { folder.value = ''; }
  });
  el('photo-reset').onclick = () => panorama?.reset();
  const full = el('photo-fullscreen');
  full.hidden = !document.fullscreenEnabled;
  full.onclick = async () => {
    try {
      if (document.fullscreenElement === panel) await document.exitFullscreen();
      else await panel.requestFullscreen();
    } catch { full.hidden = true; }
  };
  document.addEventListener('fullscreenchange', () => {
    const label = document.fullscreenElement === panel ? '退出全屏' : '全屏查看实景';
    full.title = label;
    full.setAttribute('aria-label', label);
  });
}
