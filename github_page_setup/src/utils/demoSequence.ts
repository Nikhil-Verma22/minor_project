/**
 * Desk demo sequence for the Selective Scene-Graph Memory.
 * Seven photos of the same desk from a fixed camera; between physical changes the
 * camera "re-captures" the unchanged scene. Re-captures are simulated in the
 * browser with the same model used by scripts/benchmark_memory.ts
 * (±3% exposure drift + Gaussian sensor noise σ=3), so the demo and the benchmark agree.
 */

const BASE_URL = (typeof import.meta !== 'undefined' && (import.meta as { env?: { BASE_URL?: string } }).env?.BASE_URL) || '/';

export const DEMO_SEQUENCE: { url: string; change: string }[] = [
  { url: `${BASE_URL}samples/desk/desk_1.png`, change: 'Initial scene: mug on book, laptop open' },
  { url: `${BASE_URL}samples/desk/desk_2.png`, change: 'Mug moved to the right of the laptop' },
  { url: `${BASE_URL}samples/desk/desk_3.png`, change: 'Book replaced by an open planner' },
  { url: `${BASE_URL}samples/desk/desk_4.png`, change: 'Laptop closed, phone placed on it' },
  { url: `${BASE_URL}samples/desk/desk_5.png`, change: 'Phone removed, mug moved onto the laptop' },
  { url: `${BASE_URL}samples/desk/desk_6.png`, change: 'Planner closed back into a book' },
  { url: `${BASE_URL}samples/desk/desk_7.png`, change: 'Book swapped for a thin notebook' },
];

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

async function loadBitmap(url: string): Promise<ImageBitmap> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${url}`);
  return createImageBitmap(await res.blob());
}

async function recapture(bmp: ImageBitmap, seed: number, name: string): Promise<File> {
  const canvas = document.createElement('canvas');
  canvas.width = bmp.width;
  canvas.height = bmp.height;
  const ctx = canvas.getContext('2d')!;
  ctx.drawImage(bmp, 0, 0);
  const img = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const d = img.data;
  const rand = mulberry32(seed);
  const gain = 1 + (rand() * 2 - 1) * 0.03;
  for (let i = 0; i < d.length; i += 4) {
    const u = Math.max(1e-9, rand());
    const n = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand()) * 3;
    d[i] = d[i] * gain + n;
    d[i + 1] = d[i + 1] * gain + n;
    d[i + 2] = d[i + 2] * gain + n;
  }
  ctx.putImageData(img, 0, 0);
  const blob: Blob = await new Promise((resolve) => canvas.toBlob((b) => resolve(b!), 'image/jpeg', 0.92));
  return new File([blob], name, { type: 'image/jpeg' });
}

/**
 * Returns the demo as an ordered list of files: each scene state, then `recaptures`
 * noisy observations of that unchanged state.
 */
export async function buildDemoFiles(recaptures = 2): Promise<File[]> {
  const out: File[] = [];
  for (let i = 0; i < DEMO_SEQUENCE.length; i++) {
    const s = DEMO_SEQUENCE[i];
    const res = await fetch(s.url);
    const blob = await res.blob();
    out.push(new File([blob], `desk_${i + 1}.png`, { type: 'image/png' }));
    if (recaptures > 0) {
      const bmp = await loadBitmap(s.url);
      for (let k = 1; k <= recaptures; k++) {
        out.push(await recapture(bmp, 1000 + i * 37 + k, `desk_${i + 1}_recapture_${k}.jpg`));
      }
      bmp.close();
    }
  }
  return out;
}
