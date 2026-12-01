/**
 * Identity checks of the split model on every frame in one or more folders (no timing):
 *  (1) detector + head on all pairs == published single graph (boxes and relations, bit-identical)
 *  (2) head on kept-box pairs == published relations above the app threshold (0.05)
 *  (3) head on pairs touching the first kept box == published relations of that box
 * Usage: npx tsx scripts/onnx/verify_split_frames.ts D:/sttran/frames/phone D:/sttran/frames/coffee
 */
import fs from 'fs';
import path from 'path';
import * as ort from 'onnxruntime-web';
import { loadImage, letterboxToTensor } from '../lib/nodeImage';

ort.env.wasm.numThreads = 1;
const load = (f: string) => {
  const b = fs.readFileSync(path.resolve(f));
  return ort.InferenceSession.create(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength), { executionProviders: ['wasm'] });
};
const keys = (d: Float32Array, min = 0.05) => {
  const out: string[] = [];
  for (let i = 0; i < d.length; i += 5) if (d[i + 3] >= min) out.push(`${d[i]}_${d[i + 1]}_${d[i + 2]}_${d[i + 3].toFixed(6)}`);
  return out.sort();
};

async function main() {
  const full = await load('public/models/react_pp_yolo12n.onnx');
  const det = await load('public/models/react_pp_yolo12n_det.onnx');
  const rel = await load('public/models/react_pp_yolo12n_rel.onnx');
  const dirs = process.argv.slice(2);
  const rows: any[] = [];
  for (const dir of dirs) {
    for (const file of fs.readdirSync(dir).filter((f) => /\.jpe?g$/i.test(f)).sort()) {
      const input = new ort.Tensor('float32', letterboxToTensor(loadImage(path.join(dir, file))).tensor, [1, 3, 640, 640]);
      const o = await full.run({ input });
      const D = await det.run({ input });
      const feeds = (pairs: ort.Tensor) => Object.fromEntries(rel.inputNames.map((n) => [n, n === 'pairs' ? pairs : D[n]]));
      const all = (await rel.run(feeds(D['pairs'] as ort.Tensor)))['rels'].data as Float32Array;
      const same1 = JSON.stringify(keys(all, -1)) === JSON.stringify(keys(o['rels'].data as Float32Array, -1))
        && JSON.stringify(Array.from(D['boxes'].data as Float32Array)) === JSON.stringify(Array.from(o['boxes'].data as Float32Array));
      const mask = D['keep_mask'].data as unknown as ArrayLike<number | boolean>;
      const kept: number[] = [];
      for (let i = 0; i < mask.length; i++) if (mask[i]) kept.push(i);
      let same2 = true;
      let same3 = true;
      if (kept.length > 1) {
        const kp: bigint[] = [];
        for (const a of kept) for (const b of kept) if (a !== b) kp.push(BigInt(a), BigInt(b));
        const k = (await rel.run(feeds(new ort.Tensor('int64', BigInt64Array.from(kp), [kp.length / 2, 2]))))['rels'].data as Float32Array;
        same2 = JSON.stringify(keys(k)) === JSON.stringify(keys(o['rels'].data as Float32Array));
        const sub: bigint[] = [];
        for (const b of kept.slice(1)) sub.push(BigInt(kept[0]), BigInt(b), BigInt(b), BigInt(kept[0]));
        const s = (await rel.run(feeds(new ort.Tensor('int64', BigInt64Array.from(sub), [sub.length / 2, 2]))))['rels'].data as Float32Array;
        const touches = (x: string) => x.startsWith('0_') || x.split('_')[1] === '0';
        same3 = JSON.stringify(keys(o['rels'].data as Float32Array).filter(touches)) === JSON.stringify(keys(s));
      }
      rows.push({ clip: path.basename(dir), file, kept: kept.length, identicalAll: same1, identicalKept: same2, subsetConsistent: same3 });
      process.stdout.write(same1 && same2 && same3 ? '.' : 'X');
    }
  }
  const bad = rows.filter((r) => !(r.identicalAll && r.identicalKept && r.subsetConsistent));
  fs.writeFileSync(path.resolve('docs/results/split_verification_video.json'), JSON.stringify({ frames: rows.length, failures: bad.length, rows }, null, 1));
  console.log(`\n${rows.length} frames checked, ${bad.length} failures`);
  if (bad.length) console.log(bad);
}
main().catch((e) => { console.error(e); process.exit(1); });
