/** Tune the change detector on the desk sequence. Usage: npx tsx scripts/probe_change.ts */
import path from 'path';
import { loadImage, simulateRecapture } from './lib/nodeImage';
import { signatureFromRGBA, diffSignatures } from '../src/memory/changeDetector';
import { DESK_SEQUENCE } from './sequence';

const sig = (img: { data: Uint8Array; width: number; height: number }) => signatureFromRGBA(img.data, img.width, img.height);

function ascii(map: ReturnType<typeof diffSignatures>): string {
  let s = '';
  for (let r = 0; r < map.rows; r++) {
    for (let c = 0; c < map.cols; c++) s += map.cells[r * map.cols + c] ? '#' : '.';
    s += '\n';
  }
  return s;
}

const imgs = DESK_SEQUENCE.map((s) => loadImage(path.resolve('docs/demo_assets', s.file)));
for (let i = 0; i < imgs.length; i++) {
  for (let k = 1; k <= 3; k++) {
    const m = diffSignatures(sig(imgs[i]), sig(simulateRecapture(imgs[i], i * 10 + k)));
    console.log(`${DESK_SEQUENCE[i].id} vs recapture#${k}: raw=${(m.rawChangedRatio * 100).toFixed(1)}% dilated=${(m.changedRatio * 100).toFixed(1)}%`);
  }
  if (i > 0) {
    const m = diffSignatures(sig(imgs[i - 1]), sig(imgs[i]));
    console.log(`\n${DESK_SEQUENCE[i - 1].id} -> ${DESK_SEQUENCE[i].id} (${DESK_SEQUENCE[i].change}): raw=${(m.rawChangedRatio * 100).toFixed(1)}% dilated=${(m.changedRatio * 100).toFixed(1)}% regions=${m.regions.length} ${m.timeMs.toFixed(1)}ms`);
    console.log(ascii(m));
  }
}
