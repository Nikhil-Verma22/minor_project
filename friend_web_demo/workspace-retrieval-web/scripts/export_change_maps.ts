/**
 * Exports the change detector's cell maps for each consecutive desk-sequence transition
 * (and for a simulated re-capture) to docs/results/change_maps_desk.json, for report figures.
 * Usage: npx tsx scripts/export_change_maps.ts
 */
import fs from 'fs';
import path from 'path';
import { loadImage, simulateRecapture } from './lib/nodeImage';
import { signatureFromRGBA, diffSignatures } from '../src/memory/changeDetector';
import { decideUpdateMode } from '../src/memory/selectiveMemory';
import { DESK_SEQUENCE } from './sequence';

const imgs = DESK_SEQUENCE.map((s) => loadImage(path.resolve('docs/demo_assets', s.file)));
const sig = (i: { data: Uint8Array; width: number; height: number }) => signatureFromRGBA(i.data, i.width, i.height);
const out: any[] = [];
const noise = diffSignatures(sig(imgs[0]), sig(simulateRecapture(imgs[0], 7)));
out.push({ from: 'S1', to: 'S1 re-capture', file: DESK_SEQUENCE[0].file, change: 'same scene, sensor noise + exposure drift', mode: decideUpdateMode(noise, true).mode, ...noise });
for (let i = 1; i < imgs.length; i++) {
  const m = diffSignatures(sig(imgs[i - 1]), sig(imgs[i]));
  out.push({ from: DESK_SEQUENCE[i - 1].id, to: DESK_SEQUENCE[i].id, file: DESK_SEQUENCE[i].file, change: DESK_SEQUENCE[i].change, mode: decideUpdateMode(m, true).mode, ...m });
}
fs.writeFileSync(path.resolve('docs/results/change_maps_desk.json'), JSON.stringify(out, null, 1));
console.log(out.map((o) => `${o.from}->${o.to}: ${(o.rawChangedRatio * 100).toFixed(1)}% ${o.mode} (${o.timeMs.toFixed(1)} ms)`).join('\n'));
