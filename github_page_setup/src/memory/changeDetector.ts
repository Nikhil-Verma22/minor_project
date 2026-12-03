/**
 * Change Detector.
 *
 * A cheap, model-free test of WHERE a fixed-camera scene changed between two
 * observations. It runs on a tiny downsampled "signature" of each frame
 * (default 160 px wide), so it costs a few milliseconds versus seconds for a
 * REACT++ forward pass. Its output drives the Selective Memory Update policy:
 *   - nothing changed        -> reuse the remembered scene graph (skip SGG)
 *   - a local region changed -> run SGG, but only commit edits for objects
 *                               that touch the changed cells
 *   - most of the image changed (camera moved / lights) -> full rebuild
 *
 * Robustness:
 *   - global exposure drift is removed per channel before differencing;
 *   - a pixel counts as changed only if its colour moves by > pixelThreshold;
 *   - a cell counts as changed only if > cellFraction of its pixels changed
 *     (sensor noise is spatially uncorrelated, real object motion is not);
 *   - the changed-cell mask is dilated by one cell so objects bordering the
 *     change are treated as affected.
 *
 * Pure TypeScript: runs identically in the browser and in Node benchmarks.
 */

export interface FrameSignature {
  width: number;
  height: number;
  /** Packed RGB, length width*height*3 */
  rgb: Uint8Array;
}

export interface ChangeMap {
  cols: number;
  rows: number;
  /** 1 = changed cell (after dilation), row-major, length cols*rows */
  cells: number[];
  /** Raw per-cell fraction of changed pixels (before thresholding) */
  cellScores: number[];
  /** Fraction of cells marked changed (after dilation) */
  changedRatio: number;
  /** Fraction of cells changed before dilation (used by the gate) */
  rawChangedRatio: number;
  /** Size (in cells) of the largest 4-connected region of changed cells before dilation */
  rawLargestRegionCells?: number;
  /** Bounding boxes of connected changed regions, normalised [x1,y1,x2,y2] in 0..1 */
  regions: [number, number, number, number][];
  timeMs: number;
}

export interface ChangeDetectorOptions {
  cols?: number;
  rows?: number;
  pixelThreshold?: number; // 0..255 colour distance per channel
  cellFraction?: number; // fraction of pixels in a cell that must change
  dilate?: number; // cells of dilation
}

export const DEFAULT_CHANGE_OPTIONS: Required<ChangeDetectorOptions> = {
  cols: 32,
  rows: 24,
  pixelThreshold: 28,
  cellFraction: 0.2,
  dilate: 1,
};

const now = (): number =>
  typeof performance !== 'undefined' && performance.now ? performance.now() : Date.now();

/**
 * Builds a signature from raw RGBA pixels with an area-average (box) filter.
 */
export function signatureFromRGBA(
  data: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  sigWidth = 160
): FrameSignature {
  const sw = Math.max(8, Math.min(sigWidth, width));
  const sh = Math.max(6, Math.round((height / width) * sw));
  const rgb = new Uint8Array(sw * sh * 3);
  const sx = width / sw;
  const sy = height / sh;
  for (let y = 0; y < sh; y++) {
    const y0 = Math.floor(y * sy);
    const y1 = Math.max(y0 + 1, Math.floor((y + 1) * sy));
    for (let x = 0; x < sw; x++) {
      const x0 = Math.floor(x * sx);
      const x1 = Math.max(x0 + 1, Math.floor((x + 1) * sx));
      let r = 0;
      let g = 0;
      let b = 0;
      let n = 0;
      // Stride sampling inside the box keeps this O(sigW*sigH*k) on big photos
      const stepY = Math.max(1, Math.floor((y1 - y0) / 4));
      const stepX = Math.max(1, Math.floor((x1 - x0) / 4));
      for (let yy = y0; yy < y1; yy += stepY) {
        for (let xx = x0; xx < x1; xx += stepX) {
          const i = (yy * width + xx) * 4;
          r += data[i];
          g += data[i + 1];
          b += data[i + 2];
          n++;
        }
      }
      const o = (y * sw + x) * 3;
      rgb[o] = Math.round(r / n);
      rgb[o + 1] = Math.round(g / n);
      rgb[o + 2] = Math.round(b / n);
    }
  }
  return { width: sw, height: sh, rgb };
}

/**
 * Browser helper: draws any image source into a small canvas and returns its signature.
 */
export function signatureFromImageSource(
  source: CanvasImageSource & { width: number; height: number },
  sigWidth = 160
): FrameSignature {
  const w = (source as any).naturalWidth || source.width;
  const h = (source as any).naturalHeight || source.height;
  const sw = sigWidth;
  const sh = Math.max(6, Math.round((h / w) * sw));
  const canvas: HTMLCanvasElement | OffscreenCanvas =
    typeof OffscreenCanvas !== 'undefined'
      ? new OffscreenCanvas(sw, sh)
      : Object.assign(document.createElement('canvas'), { width: sw, height: sh });
  const ctx = canvas.getContext('2d') as CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;
  (ctx as CanvasRenderingContext2D).imageSmoothingQuality = 'high';
  ctx.drawImage(source, 0, 0, w, h, 0, 0, sw, sh);
  const { data } = ctx.getImageData(0, 0, sw, sh);
  const rgb = new Uint8Array(sw * sh * 3);
  for (let i = 0, o = 0; i < data.length; i += 4, o += 3) {
    rgb[o] = data[i];
    rgb[o + 1] = data[i + 1];
    rgb[o + 2] = data[i + 2];
  }
  return { width: sw, height: sh, rgb };
}

export function serializeSignature(sig: FrameSignature): { width: number; height: number; rgb: number[] } {
  return { width: sig.width, height: sig.height, rgb: Array.from(sig.rgb) };
}

export function deserializeSignature(raw: { width: number; height: number; rgb: number[] | Uint8Array }): FrameSignature {
  return { width: raw.width, height: raw.height, rgb: raw.rgb instanceof Uint8Array ? raw.rgb : Uint8Array.from(raw.rgb) };
}

function channelMeans(sig: FrameSignature): [number, number, number] {
  let r = 0;
  let g = 0;
  let b = 0;
  const n = sig.width * sig.height;
  for (let i = 0; i < sig.rgb.length; i += 3) {
    r += sig.rgb[i];
    g += sig.rgb[i + 1];
    b += sig.rgb[i + 2];
  }
  return [r / n, g / n, b / n];
}

/**
 * Compares two signatures and returns a cell-level change map.
 * Signatures of different size are treated as a full change (new camera/resolution).
 */
export function diffSignatures(
  prev: FrameSignature,
  curr: FrameSignature,
  options: ChangeDetectorOptions = {}
): ChangeMap {
  const t0 = now();
  const o = { ...DEFAULT_CHANGE_OPTIONS, ...options };
  const { cols, rows } = o;
  const total = cols * rows;

  if (prev.width !== curr.width || prev.height !== curr.height) {
    return {
      cols,
      rows,
      cells: new Array(total).fill(1),
      cellScores: new Array(total).fill(1),
      changedRatio: 1,
      rawChangedRatio: 1,
      regions: [[0, 0, 1, 1]],
      timeMs: now() - t0,
    };
  }

  // Exposure / white-balance compensation: match channel means of curr to prev
  const mp = channelMeans(prev);
  const mc = channelMeans(curr);
  const gain = [mp[0] / Math.max(1, mc[0]), mp[1] / Math.max(1, mc[1]), mp[2] / Math.max(1, mc[2])];

  const changedCount = new Array(total).fill(0);
  const pixelCount = new Array(total).fill(0);
  const { width: w, height: h } = curr;

  for (let y = 0; y < h; y++) {
    const cy = Math.min(rows - 1, Math.floor((y / h) * rows));
    for (let x = 0; x < w; x++) {
      const cx = Math.min(cols - 1, Math.floor((x / w) * cols));
      const i = (y * w + x) * 3;
      const dr = Math.abs(prev.rgb[i] - curr.rgb[i] * gain[0]);
      const dg = Math.abs(prev.rgb[i + 1] - curr.rgb[i + 1] * gain[1]);
      const db = Math.abs(prev.rgb[i + 2] - curr.rgb[i + 2] * gain[2]);
      const c = cy * cols + cx;
      pixelCount[c]++;
      if (Math.max(dr, dg, db) > o.pixelThreshold) changedCount[c]++;
    }
  }

  const cellScores = changedCount.map((v, i) => (pixelCount[i] > 0 ? v / pixelCount[i] : 0));
  const raw: number[] = cellScores.map((s) => (s > o.cellFraction ? 1 : 0));
  const rawChanged = raw.reduce((a, b) => a + b, 0);

  // Dilation
  const cells = raw.slice();
  for (let d = 0; d < o.dilate; d++) {
    const src = cells.slice();
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        if (src[r * cols + c]) continue;
        let hit = false;
        for (let dr = -1; dr <= 1 && !hit; dr++) {
          for (let dc = -1; dc <= 1 && !hit; dc++) {
            const rr = r + dr;
            const cc = c + dc;
            if (rr >= 0 && rr < rows && cc >= 0 && cc < cols && src[rr * cols + cc]) hit = true;
          }
        }
        if (hit) cells[r * cols + c] = 1;
      }
    }
  }

  const changed = cells.reduce((a, b) => a + b, 0);
  return {
    cols,
    rows,
    cells,
    cellScores: cellScores.map((s) => Math.round(s * 1000) / 1000),
    changedRatio: changed / total,
    rawChangedRatio: rawChanged / total,
    rawLargestRegionCells: largestComponent(raw, cols, rows),
    regions: connectedRegions(cells, cols, rows),
    timeMs: now() - t0,
  };
}

/** Number of cells in the largest 4-connected component of a binary cell mask. */
export function largestComponent(cells: number[], cols: number, rows: number): number {
  const seen = new Uint8Array(cells.length);
  let best = 0;
  for (let i = 0; i < cells.length; i++) {
    if (!cells[i] || seen[i]) continue;
    let size = 0;
    const stack = [i];
    seen[i] = 1;
    while (stack.length) {
      const k = stack.pop()!;
      size++;
      const c = k % cols;
      for (const n of [k - cols, k + cols, c > 0 ? k - 1 : -1, c < cols - 1 ? k + 1 : -1]) {
        if (n >= 0 && n < cols * rows && cells[n] && !seen[n]) {
          seen[n] = 1;
          stack.push(n);
        }
      }
    }
    best = Math.max(best, size);
  }
  return best;
}

/** 4-connected components of changed cells, returned as normalised boxes. */
export function connectedRegions(cells: number[], cols: number, rows: number): [number, number, number, number][] {
  const seen = new Uint8Array(cells.length);
  const out: [number, number, number, number][] = [];
  for (let i = 0; i < cells.length; i++) {
    if (!cells[i] || seen[i]) continue;
    let minC = cols;
    let minR = rows;
    let maxC = -1;
    let maxR = -1;
    const stack = [i];
    seen[i] = 1;
    while (stack.length) {
      const k = stack.pop()!;
      const r = Math.floor(k / cols);
      const c = k % cols;
      minC = Math.min(minC, c);
      maxC = Math.max(maxC, c);
      minR = Math.min(minR, r);
      maxR = Math.max(maxR, r);
      const nbrs = [k - cols, k + cols, c > 0 ? k - 1 : -1, c < cols - 1 ? k + 1 : -1];
      for (const n of nbrs) {
        if (n >= 0 && n < cells.length && cells[n] && !seen[n]) {
          seen[n] = 1;
          stack.push(n);
        }
      }
    }
    out.push([minC / cols, minR / rows, (maxC + 1) / cols, (maxR + 1) / rows]);
  }
  return out;
}

/**
 * Fraction of an object's bounding box (in image pixels) covered by changed cells.
 */
export function boxChangeCoverage(
  bbox: [number, number, number, number],
  imgW: number,
  imgH: number,
  map: Pick<ChangeMap, 'cells' | 'cols' | 'rows'>
): number {
  const { cols, rows, cells } = map;
  const c0 = Math.max(0, Math.floor((bbox[0] / imgW) * cols));
  const c1 = Math.min(cols - 1, Math.floor((Math.max(bbox[0], bbox[2] - 1) / imgW) * cols));
  const r0 = Math.max(0, Math.floor((bbox[1] / imgH) * rows));
  const r1 = Math.min(rows - 1, Math.floor((Math.max(bbox[1], bbox[3] - 1) / imgH) * rows));
  let hit = 0;
  let n = 0;
  for (let r = r0; r <= r1; r++) {
    for (let c = c0; c <= c1; c++) {
      n++;
      if (cells[r * cols + c]) hit++;
    }
  }
  return n > 0 ? hit / n : 0;
}
