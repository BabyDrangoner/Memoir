// MatterSim NavGraph.cpp loads raw faces 2,4,0,5,1,3 as +X,-X,+Y,-Y,+Z,-Z.
// Use the scan-local connectivity rotation to put the camera in this cube frame.
const verticalFov = Math.PI / 3;
const defaultPose = [-1, 0, 0, 0, 0, 0, -1, 0, 0, -1, 0, 0, 0, 0, 0, 1];

function inverseRotation(pose) {
  if (pose.length !== 16 || !Array.from(pose).every(Number.isFinite)) {
    throw new Error('视点姿态需要 16 个有限数值');
  }
  const [a, b, c, , d, e, f, , g, h, i] = pose;
  const inv = [e*i-f*h, c*h-b*i, b*f-c*e, f*g-d*i, a*i-c*g, c*d-a*f, d*h-e*g, b*g-a*h, a*e-b*d];
  const det = a*inv[0] + b*inv[3] + c*inv[6];
  if (Math.abs(det) < 1e-8) throw new Error('视点姿态的旋转矩阵无效');
  return inv.map(x => x / det);
}

export function cameraBasis(heading = 0, elevation = 0, pose = defaultPose) {
  if (!Number.isFinite(heading) || !Number.isFinite(elevation)) throw new Error('相机角度无效');
  const inverse = inverseRotation(pose ?? defaultPose);
  const sh = Math.sin(heading), ch = Math.cos(heading);
  const se = Math.sin(elevation), ce = Math.cos(elevation);
  // Invert MatterSim's View = Rx(-π/2 + elevation) · Rz(π + heading).
  // glReadPixels writes the lower framebuffer row into the top image row.
  function toCube([x, y, z]) {
    return [0, 3, 6].map(i => inverse[i]*x + inverse[i+1]*y + inverse[i+2]*z);
  }
  return {
    right: toCube([-ch, sh, 0]),
    up: toCube([sh*se, ch*se, -ce]),
    forward: toCube([-sh*ce, -ch*ce, -se])
  };
}

// Rasterize a perspective view of the horizontal 6×1 raw-order strip. Each
// face uses OpenGL cubemap UVs and bilinear filtering, clamped at its edges.
export function projectCube(atlas, target, { right, up, forward }) {
  const { data: src, height: side, width: stride } = atlas;
  const { data: dst, width, height } = target;
  const pixel = 2 * Math.tan(verticalFov / 2) / height;
  const left = (0.5 - width / 2) * pixel;
  const dx = right.map(component => component * pixel);
  let output = 0;
  for (let row = 0; row < height; row++) {
    const high = (height / 2 - row - 0.5) * pixel;
    let x = forward[0] + left*right[0] + high*up[0];
    let y = forward[1] + left*right[1] + high*up[1];
    let z = forward[2] + left*right[2] + high*up[2];
    for (let col = 0; col < width; col++, x += dx[0], y += dx[1], z += dx[2]) {
      const ax = Math.abs(x), ay = Math.abs(y), az = Math.abs(z);
      let face, s, t, major;
      if (ax >= ay && ax >= az) {
        face = x >= 0 ? 2 : 4;
        s = x >= 0 ? -z : z;
        t = -y;
        major = ax;
      } else if (ay >= az) {
        face = y >= 0 ? 0 : 5;
        s = x;
        t = y >= 0 ? z : -z;
        major = ay;
      } else {
        face = z >= 0 ? 1 : 3;
        s = z >= 0 ? x : -x;
        t = -y;
        major = az;
      }
      const u = Math.min(side - 1, Math.max(0, (1 + s/major)*side/2 - 0.5));
      const v = Math.min(side - 1, Math.max(0, (1 + t/major)*side/2 - 0.5));
      const x0 = Math.floor(u), y0 = Math.floor(v);
      const du = u - x0, dv = v - y0;
      const a = 4 * (y0*stride + face*side + x0);
      const b = x0 + 1 < side ? a + 4 : a;
      const c = y0 + 1 < side ? a + 4*stride : a;
      const d = c + (b - a);
      for (let k = 0; k < 3; k++) {
        const top = src[a+k] + du*(src[b+k] - src[a+k]);
        const bottom = src[c+k] + du*(src[d+k] - src[c+k]);
        dst[output++] = top + dv*(bottom - top);
      }
      dst[output++] = 255;
    }
  }
}

async function readAtlas(asset, signal) {
  const packed = typeof asset?.strip === 'string' && asset.strip.length > 0;
  const urls = packed ? [asset.strip] : asset?.faces;
  if ((!packed && urls?.length !== 6) || !Array.isArray(urls) ||
      Array.from(urls).some(url => typeof url !== 'string' || !url.length)) {
    throw new Error('需要一张六面横拼图，或完整的六张立方体图像');
  }
  // Fetch in parallel so aborting a seek also stops all outstanding requests.
  const blobs = await Promise.all(urls.map(async (url, i) => {
    const response = await fetch(url, { signal });
    if (!response.ok) throw new Error(packed ? '无法读取全景拼图' : '无法读取全景面 ' + i);
    return response.blob();
  }));
  const staging = document.createElement('canvas');
  const ctx = staging.getContext('2d', { willReadFrequently: true });
  let size;
  for (const [index, blob] of blobs.entries()) {
    signal.throwIfAborted();
    const bitmap = await createImageBitmap(blob);
    try {
      signal.throwIfAborted();
      const side = bitmap.height;
      if (!side || bitmap.width !== (packed ? 6 : 1)*side || (size && size !== side)) {
        throw new Error(packed ? '拼图宽高比需要为 6:1' : '六张全景面需要是相同尺寸的正方形');
      }
      if (!size) {
        size = side;
        staging.width = size * 6;
        staging.height = size;
      }
      ctx.drawImage(bitmap, index*size, 0);
    } finally {
      bitmap.close();
    }
  }
  return ctx.getImageData(0, 0, staging.width, staging.height);
}

export class Panorama {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    canvas.style.touchAction = 'none';
    canvas.style.cursor = 'grab';
    canvas.addEventListener('pointerdown', event => {
      if (!this.atlas || !event.isPrimary || event.button !== 0) return;
      this.drag = [event.clientX, event.clientY];
      canvas.setPointerCapture(event.pointerId);
      canvas.style.cursor = 'grabbing';
    });
    canvas.addEventListener('pointermove', event => {
      if (!event.isPrimary || !this.drag) return;
      const radiansPerPixel = verticalFov / Math.max(1, canvas.clientHeight);
      this.heading -= (event.clientX - this.drag[0]) * radiansPerPixel;
      this.elevation = Math.max(-Math.PI / 2, Math.min(Math.PI / 2,
        this.elevation + (event.clientY - this.drag[1]) * radiansPerPixel));
      this.drag = [event.clientX, event.clientY];
      this.queueRender();
    });
    canvas.addEventListener('lostpointercapture', () => {
      this.drag = null;
      canvas.style.cursor = 'grab';
    });
    this.observer = new ResizeObserver(() => this.queueRender());
    this.observer.observe(canvas);
  }

  async show(asset, { heading = 0, elevation = 0, pose } = {}) {
    this.clear();
    cameraBasis(heading, elevation, pose); // Validate before fetching imagery.
    const request = new AbortController();
    this.request = request;
    try {
      const atlas = await readAtlas(asset, request.signal);
      request.signal.throwIfAborted();
      this.atlas = atlas;
      this.initial = { heading, elevation, pose };
      this.reset();
    } catch (error) {
      if (this.request === request) this.clear();
      throw error;
    }
  }

  clear() {
    this.request?.abort();
    this.request = null;
    if (this.frame !== undefined) cancelAnimationFrame(this.frame);
    this.frame = undefined;
    this.atlas = null;
    this.initial = null;
    this.drag = null;
    this.canvas.style.cursor = 'grab';
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  reset() {
    if (!this.initial) return;
    this.heading = this.initial.heading;
    this.elevation = this.initial.elevation;
    this.draw();
  }

  queueRender() {
    if (!this.atlas || this.frame !== undefined) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = undefined;
      this.draw();
    });
  }

  draw() {
    if (!this.atlas) return;
    const { width, height } = this.canvas.getBoundingClientRect();
    if (!width || !height) return; // Re-render when the hidden panel opens.
    // Bound the per-frame work on high-density screens while retaining the
    // full source atlas for subsequent rotations.
    const scale = Math.min(window.devicePixelRatio || 1, Math.sqrt(900000 / (width*height)));
    const w = Math.max(1, Math.round(width*scale)), h = Math.max(1, Math.round(height*scale));
    if (!this.output || this.output.width !== w || this.output.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.output = this.ctx.createImageData(w, h);
    }
    projectCube(this.atlas, this.output, cameraBasis(this.heading, this.elevation, this.initial.pose));
    this.ctx.putImageData(this.output, 0, 0);
  }
}
