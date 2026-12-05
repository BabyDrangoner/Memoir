// Folder selections supply File objects without reading their image bytes. Only the
// displayed viewpoint needs object URLs, even when a whole scans tree is attached.
const number = '[+-]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][+-]?\\d+)?';
const fixedView = new RegExp('^([a-zA-Z0-9-]+)_([a-zA-Z0-9-]+)_(' + number + ')_(' + number + ')\\.png$');
const faceName = /^([\w-]+)_skybox([0-5])(?:_(sami|small))?\.jpe?g$/i;
const stripName = /^([\w-]+)_skybox_small\.jpe?g$/i;

function describe(file, activeScan) {
  const path = (file.webkitRelativePath || file.name).split('/');
  if (path.some(part => part.startsWith('.'))) return null;
  const name = path.pop();
  if (path.at(-1) === 'matterport_skybox_images') {
    const scan = path.at(-2) || activeScan;
    if (!scan) return null;
    const strip = stripName.exec(name);
    if (strip) return { scan, viewpoint: strip[1], kind: 'strip', file };
    const face = faceName.exec(name);
    if (face) return {
      scan, viewpoint: face[1], kind: 'face', index: Number(face[2]),
      variant: face[3]?.toLowerCase() || 'original', file,
    };
  }
  const fixed = fixedView.exec(name);
  if (!fixed) return null;
  const [, scan, viewpoint, h, e] = fixed;
  const heading = Number(h), elevation = Number(e);
  if (!Number.isFinite(heading) || !Number.isFinite(elevation)) return null;
  return { scan, viewpoint, kind: 'image', file, heading, elevation };
}

function addFile(group, item) {
  if (item.kind === 'face') {
    const faces = group.variants.get(item.variant) || new Map();
    faces.set(item.index, item.file);
    group.variants.set(item.variant, faces);
  } else if (item.kind === 'strip') {
    group.strip = item.file;
  } else if (!group.image || item.file.name < group.image.file.name) {
    group.image = item;
  }
}

function completeAsset(group) {
  if (group.strip) return { strip: group.strip };
  // Keep all six faces at one resolution; a partial full-size and partial
  // downsized set cannot be combined into a consistent cubemap.
  for (const variant of ['sami', 'original', 'small']) {
    const faces = group.variants.get(variant);
    if (faces?.size === 6) return { faces: Array.from({ length: 6 }, (_, i) => faces.get(i)) };
  }
  if (!group.image) return null;
  const { file, heading, elevation } = group.image;
  return { image: file, heading, elevation };
}

export class LocalImages {
  constructor() {
    this.files = new Map();
    this.urls = [];
  }

  attach(files, activeScan) {
    const groups = new Map();
    for (const file of files) {
      const item = describe(file, activeScan);
      if (!item) continue;
      const key = item.scan + '\0' + item.viewpoint;
      const group = groups.get(key) || { variants: new Map() };
      addFile(group, item);
      groups.set(key, group);
    }
    let viewpoints = 0;
    for (const [key, group] of groups) {
      const entry = completeAsset(group);
      if (!entry) continue;
      // An additional perspective still can coexist with an attached skybox.
      const prior = this.files.get(key);
      if (!entry.image || !(prior?.faces || prior?.strip)) this.files.set(key, entry);
      viewpoints++;
    }
    if (!viewpoints) {
      throw new Error('未找到可用视点。请选择含六张同组立方体面图、合并全景图或 MatterSim 定向截图的目录。');
    }
    return { viewpoints };
  }

  asset(scan, viewpoint) {
    const entry = this.files.get(scan + '\0' + viewpoint);
    if (entry && entry === this.current) return this.display;
    this.release();
    if (!entry) return null;
    const objectURL = file => {
      const url = URL.createObjectURL(file);
      this.urls.push(url);
      return url;
    };
    try {
      if (entry.faces) this.display = { faces: entry.faces.map(objectURL) };
      else if (entry.strip) this.display = { strip: objectURL(entry.strip) };
      else this.display = { ...entry, image: objectURL(entry.image) };
      this.current = entry;
      return this.display;
    } catch (error) {
      this.release();
      throw error;
    }
  }

  release() {
    for (const url of this.urls) URL.revokeObjectURL(url);
    this.urls = [];
    this.current = null;
    this.display = null;
  }
}
