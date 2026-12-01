/**
 * Node-side image helpers for offline benchmarks (no browser canvas available).
 * Decodes PNG/JPEG into RGBA, letterboxes to 640x640 exactly like the browser
 * preprocessing (bilinear resize + rgb(114,114,114) padding), and can add
 * simulated sensor noise for "static re-capture" experiments.
 */
import fs from 'fs';
import path from 'path';
import { PNG } from 'pngjs';
import jpeg from 'jpeg-js';

export interface RGBAImage {
  width: number;
  height: number;
  data: Uint8Array; // RGBA
}

export function loadImage(file: string): RGBAImage {
  const buf = fs.readFileSync(file);
  const ext = path.extname(file).toLowerCase();
  if (ext === '.png') {
    const png = PNG.sync.read(buf);
    return { width: png.width, height: png.height, data: new Uint8Array(png.data) };
  }
  const img = jpeg.decode(buf, { useTArray: true, formatAsRGBA: true });
  return { width: img.width, height: img.height, data: new Uint8Array(img.data) };
}

function sampleBilinear(img: RGBAImage, x: number, y: number, c: number): number {
  const x0 = Math.max(0, Math.min(img.width - 1, Math.floor(x)));
  const y0 = Math.max(0, Math.min(img.height - 1, Math.floor(y)));
  const x1 = Math.min(img.width - 1, x0 + 1);
  const y1 = Math.min(img.height - 1, y0 + 1);
  const fx = Math.max(0, Math.min(1, x - x0));
  const fy = Math.max(0, Math.min(1, y - y0));
  const i00 = (y0 * img.width + x0) * 4 + c;
  const i10 = (y0 * img.width + x1) * 4 + c;
  const i01 = (y1 * img.width + x0) * 4 + c;
  const i11 = (y1 * img.width + x1) * 4 + c;
  const top = img.data[i00] * (1 - fx) + img.data[i10] * fx;
  const bot = img.data[i01] * (1 - fx) + img.data[i11] * fx;
  return top * (1 - fy) + bot * fy;
}

export interface NodeLetterbox {
  tensor: Float32Array;
  r: number;
  padX: number;
  padY: number;
  newW: number;
  newH: number;
  origW: number;
  origH: number;
}

export function letterboxToTensor(img: RGBAImage, target = 640): NodeLetterbox {
  const origW = img.width;
  const origH = img.height;
  const r = Math.min(target / origH, target / origW);
  const newW = Math.round(origW * r);
  const newH = Math.round(origH * r);
  const padX = Math.floor((target - newW) / 2);
  const padY = Math.floor((target - newH) / 2);
  const plane = target * target;
  const tensor = new Float32Array(3 * plane).fill(114 / 255);
  for (let y = 0; y < newH; y++) {
    const sy = (y + 0.5) / r - 0.5;
    for (let x = 0; x < newW; x++) {
      const sx = (x + 0.5) / r - 0.5;
      const p = (y + padY) * target + (x + padX);
      tensor[p] = sampleBilinear(img, sx, sy, 0) / 255;
      tensor[plane + p] = sampleBilinear(img, sx, sy, 1) / 255;
      tensor[2 * plane + p] = sampleBilinear(img, sx, sy, 2) / 255;
    }
  }
  return { tensor, r, padX, padY, newW, newH, origW, origH };
}

/** Deterministic PRNG so noisy re-captures are reproducible. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Simulates a re-capture of an unchanged scene by a fixed camera:
 * global exposure drift + per-pixel Gaussian sensor noise.
 */
export function simulateRecapture(img: RGBAImage, seed: number, noiseSigma = 3, exposureJitter = 0.03): RGBAImage {
  const rand = mulberry32(seed);
  const gain = 1 + (rand() * 2 - 1) * exposureJitter;
  const out = new Uint8Array(img.data.length);
  for (let i = 0; i < img.data.length; i += 4) {
    // Box-Muller
    const u = Math.max(1e-9, rand());
    const v = rand();
    const n = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v) * noiseSigma;
    for (let c = 0; c < 3; c++) {
      out[i + c] = Math.max(0, Math.min(255, Math.round(img.data[i + c] * gain + n)));
    }
    out[i + 3] = 255;
  }
  return { width: img.width, height: img.height, data: out };
}
