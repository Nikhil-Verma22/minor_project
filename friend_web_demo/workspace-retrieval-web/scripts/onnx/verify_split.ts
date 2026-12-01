/**
 * Verifies the detector/relation split against the original single-graph model,
 * and measures where the time goes.
 *
 *  1. det -> rel(all pairs)            must equal the original `rels` (exact)
 *  2. det -> rel(pairs among kept boxes) must equal the original `rels`
 *     (the app only ever uses relations between kept boxes)
 *  3. per-pair independence: rel(subset) scores == the same pairs' scores in rel(all)
 *  4. timings: original, detector, relation head at P = all / kept / dirty-like subset
 *
 * Usage: npx tsx scripts/onnx/verify_split.ts
 */
import fs from 'fs';
import path from 'path';
import * as ort from 'onnxruntime-web';
import { loadImage, letterboxToTensor } from '../lib/nodeImage';
import { DESK_SEQUENCE } from '../sequence';

ort.env.wasm.numThreads = 1;

const load = (f: string) => {
  const b = fs.readFileSync(path.resolve(f));
  return ort.InferenceSession.create(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength), { executionProviders: ['wasm'] });
};

/** The app's own relation threshold (DEFAULT_THRESHOLDS.relationConfidence). */
const APP_REL_THRESHOLD = 0.05;

/**
 * Triplet keys at or above the app threshold. The model's final TopK has a fixed
 * number of output slots, so scoring fewer pairs can only ADD sub-threshold
 * relations; every relation the app actually uses must be identical.
 */
const keyRels = (d: Float32Array, minScore = APP_REL_THRESHOLD) => {
  const out: string[] = [];
  for (let i = 0; i < d.length; i += 5) if (d[i + 3] >= minScore) out.push(`${d[i]}_${d[i + 1]}_${d[i + 2]}_${d[i + 3].toFixed(6)}`);
  return out.sort();
};

const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];

async function timeIt<T>(fn: () => Promise<T>, reps = 5): Promise<{ v: T; ms: number; lo: number; hi: number }> {
  let v!: T;
  const ts: number[] = [];
  await fn(); // warm-up, not timed
  for (let r = 0; r < reps; r++) {
    const t0 = performance.now();
    v = await fn();
    ts.push(performance.now() - t0);
  }
  const s = [...ts].sort((a, b) => a - b);
  return { v, ms: median(ts), lo: s[1], hi: s[s.length - 2] }; // median and inner range (2nd..4th of 5)
}

async function main() {
  const full = await load('public/models/react_pp_yolo12n.onnx');
  const det = await load('public/models/react_pp_yolo12n_det.onnx');
  const rel = await load('public/models/react_pp_yolo12n_rel.onnx');
  console.log('det inputs', det.inputNames, 'outputs', det.outputNames);
  console.log('rel inputs', rel.inputNames, 'outputs', rel.outputNames);

  const rows: any[] = [];
  let allOk = true;
  for (const s of DESK_SEQUENCE) {
    const img = loadImage(path.resolve('docs/demo_assets', s.file));
    const input = new ort.Tensor('float32', letterboxToTensor(img).tensor, [1, 3, 640, 640]);

    const o = await timeIt(() => full.run({ input }));
    const d = await timeIt(() => det.run({ input }));
    const D = d.v;
    const relFeeds = (pairs: ort.Tensor) => {
      const f: Record<string, ort.Tensor> = {};
      for (const n of rel.inputNames) f[n] = n === 'pairs' ? pairs : D[n];
      return f;
    };

    // 1. all pairs
    const rAll = await timeIt(() => rel.run(relFeeds(D['pairs'])));
    const same1 = JSON.stringify(keyRels(rAll.v['rels'].data as Float32Array, -1)) === JSON.stringify(keyRels(o.v['rels'].data as Float32Array, -1));
    const sameBoxes = JSON.stringify(Array.from(D['boxes'].data as Float32Array)) === JSON.stringify(Array.from(o.v['boxes'].data as Float32Array));

    // 2. only pairs among kept proposals
    const mask = D['keep_mask'].data as unknown as Uint8Array | boolean[];
    const kept: number[] = [];
    for (let i = 0; i < mask.length; i++) if (mask[i]) kept.push(i);
    const kp: bigint[] = [];
    for (const a of kept) for (const b of kept) if (a !== b) kp.push(BigInt(a), BigInt(b));
    const keptPairs = new ort.Tensor('int64', BigInt64Array.from(kp), [kp.length / 2, 2]);
    const rKept = await timeIt(() => rel.run(relFeeds(keptPairs)));
    const same2 = JSON.stringify(keyRels(rKept.v['rels'].data as Float32Array)) === JSON.stringify(keyRels(o.v['rels'].data as Float32Array));

    // 3. a "dirty" subset: pairs touching the first kept proposal only.
    //    Its above-threshold relations must be exactly the original relations of those pairs.
    const sub: bigint[] = [];
    if (kept.length > 1) for (const b of kept.slice(1)) sub.push(BigInt(kept[0]), BigInt(b), BigInt(b), BigInt(kept[0]));
    let same3 = true;
    let rSubMs = 0;
    if (sub.length) {
      const rSub = await timeIt(() => rel.run(relFeeds(new ort.Tensor('int64', BigInt64Array.from(sub), [sub.length / 2, 2]))));
      rSubMs = rSub.ms;
      // output indices are final-box indices; the first kept proposal is final box 0
      const touchesFirst = (k: string) => k.startsWith('0_') || k.split('_')[1] === '0';
      const expected = keyRels(o.v['rels'].data as Float32Array).filter(touchesFirst);
      const got = keyRels(rSub.v['rels'].data as Float32Array);
      same3 = JSON.stringify(expected) === JSON.stringify(got);
    }

    const ok = same1 && same2 && same3 && sameBoxes;
    allOk &&= ok;
    const nAll = (D['pairs'].dims[0] as number);
    rows.push({
      state: s.id,
      proposals: mask.length,
      kept: kept.length,
      pairsAll: nAll,
      pairsKept: kp.length / 2,
      pairsSub: sub.length / 2,
      fullMs: Math.round(o.ms),
      fullRange: [Math.round(o.lo), Math.round(o.hi)],
      detMs: Math.round(d.ms),
      detRange: [Math.round(d.lo), Math.round(d.hi)],
      relAllMs: Math.round(rAll.ms),
      relAllRange: [Math.round(rAll.lo), Math.round(rAll.hi)],
      relKeptMs: Math.round(rKept.ms),
      relSubMs: Math.round(rSubMs),
      identicalAll: same1 && sameBoxes,
      identicalKept: same2,
      subsetConsistent: same3,
    });
    console.log(rows[rows.length - 1]);
  }
  fs.writeFileSync(path.resolve('docs/results/split_verification.json'), JSON.stringify({ allIdentical: allOk, rows }, null, 2));
  console.log(allOk ? '\nSPLIT VERIFIED: outputs identical to the original model on all frames' : '\nMISMATCH FOUND');
  if (!allOk) process.exit(1);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
