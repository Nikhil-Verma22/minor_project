/**
 * Why do relation outputs differ when only a subset of pairs is scored?
 * Compares, per (subject, object, predicate), the score from the all-pairs run with the kept-pairs run.
 * Usage: npx tsx scripts/onnx/diagnose_pairs.ts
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

function toMap(d: Float32Array) {
  const m = new Map<string, number[]>();
  for (let i = 0; i < d.length; i += 5) m.set(`${d[i]}_${d[i + 1]}_${d[i + 2]}`, [d[i + 3], d[i + 4]]);
  return m;
}

async function main() {
  const det = await load('public/models/react_pp_yolo12n_det.onnx');
  const rel = await load('public/models/react_pp_yolo12n_rel.onnx');
  const img = loadImage(path.resolve('docs/demo_assets/frame_1.png'));
  const D = await det.run({ input: new ort.Tensor('float32', letterboxToTensor(img).tensor, [1, 3, 640, 640]) });
  const feeds = (pairs: ort.Tensor) => Object.fromEntries(rel.inputNames.map((n) => [n, n === 'pairs' ? pairs : D[n]]));

  const mask = D['keep_mask'].data as unknown as ArrayLike<number | boolean>;
  const kept: number[] = [];
  for (let i = 0; i < mask.length; i++) if (mask[i]) kept.push(i);
  const kp: bigint[] = [];
  for (const a of kept) for (const b of kept) if (a !== b) kp.push(BigInt(a), BigInt(b));

  const A = toMap((await rel.run(feeds(D['pairs'])))['rels'].data as Float32Array);
  const keptOut = await rel.run(feeds(new ort.Tensor('int64', BigInt64Array.from(kp), [kp.length / 2, 2])));
  const K = toMap(keptOut['rels'].data as Float32Array);
  console.log(`kept proposals: ${kept.length}; rels all-pairs run: ${A.size}, kept-pairs run: ${K.size}`);

  let both = 0;
  let maxTriplet = 0;
  let maxRel = 0;
  const onlyA: string[] = [];
  const onlyK: string[] = [];
  for (const [k, v] of A) {
    const w = K.get(k);
    if (!w) { onlyA.push(`${k}:${v[0].toFixed(3)}`); continue; }
    both++;
    maxTriplet = Math.max(maxTriplet, Math.abs(v[0] - w[0]));
    maxRel = Math.max(maxRel, Math.abs(v[1] - w[1]));
  }
  for (const [k, v] of K) if (!A.has(k)) onlyK.push(`${k}:${v[0].toFixed(3)}`);
  console.log(`shared triplets: ${both}; max |Δ triplet score| = ${maxTriplet.toExponential(2)}, max |Δ predicate score| = ${maxRel.toExponential(2)}`);
  console.log(`only in all-pairs run (${onlyA.length}):`, onlyA.slice(0, 12).join(' '));
  console.log(`only in kept-pairs run (${onlyK.length}):`, onlyK.slice(0, 12).join(' '));
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
