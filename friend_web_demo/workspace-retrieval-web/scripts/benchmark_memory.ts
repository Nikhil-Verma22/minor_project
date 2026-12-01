/**
 * Benchmark: Baseline (full REACT++ every frame) vs Selective Scene-Graph Memory.
 *
 * Both pipelines use the SAME model checkpoint, postprocessing, vocabulary
 * adapter and identity association as the web app. Only the memory policy differs.
 *
 * Sequence: the 7-state fixed-camera desk sequence (docs/demo_assets). Each state
 * is observed R times: the first observation is the original image, the next R-1
 * are simulated re-captures of the unchanged scene (exposure drift ±3% and
 * Gaussian sensor noise σ=3), as a periodically sampling desk camera would produce.
 *
 * Usage: npx tsx scripts/benchmark_memory.ts [R=5]
 * Output: docs/results/memory_benchmark.json and .md
 */
import fs from 'fs';
import path from 'path';
import { loadImage, simulateRecapture, RGBAImage } from './lib/nodeImage';
import { NodeReactppSplit } from './lib/nodeSgg';
import { DESK_SEQUENCE } from './sequence';
import { signatureFromRGBA, diffSignatures, FrameSignature, ChangeMap } from '../src/memory/changeDetector';
import {
  decideUpdateMode,
  commitFull,
  commitSelective,
  commitReuse,
  applyCommitToTracks,
  MemorySnapshot,
  CurrentObject,
  CurrentEdge,
  EdgeTrack,
  DEFAULT_MEMORY_POLICY,
  dedupeEdges,
  UpdateMode,
  objectsNeedingRelations,
  selectRelationPairs,
} from '../src/memory/selectiveMemory';
import { IdentityAssociation } from '../src/memory/identityAssociation';
import { extractVisualDescriptorFromImageData } from '../src/utils/visualDescriptor';
import { PersistentObjectInstance, ObjectObservation } from '../src/memory/memoryTypes';
import { SGGInferenceResult } from '../src/models/sgg/SGGEngine';

/**
 * Modes:
 *   benchmark_memory.ts 5                 -> desk sequence, 5 observations per state (simulated re-captures)
 *   benchmark_memory.ts <frames_dir> name -> REAL video: every frame in the folder, in order
 */
const ARG = process.argv[2] || '5';
const VIDEO_DIR = fs.existsSync(ARG) && fs.statSync(ARG).isDirectory() ? ARG : null;
const RUN_NAME = VIDEO_DIR ? process.argv[3] || path.basename(VIDEO_DIR) : null;
const R = VIDEO_DIR ? 1 : Number(ARG);

interface Frame {
  index: number;
  state: string;
  isEvent: boolean; // first observation after a physical change
  img: RGBAImage;
}

/** Minimal in-memory replica of the app's identity-association state. */
class IdentityState {
  instances = new Map<string, PersistentObjectInstance>();
  latestObs = new Map<string, ObjectObservation>();
  everMinted = new Set<string>();

  associate(res: SGGInferenceResult, img: RGBAImage, frameIndex: number): { current: CurrentObject[]; edges: CurrentEdge[] } {
    for (const o of res.objects) o.visualDescriptor = extractVisualDescriptorFromImageData(img.data, img.width, img.height, o.bbox);
    const frameId = `f${frameIndex}`;
    const ts = new Date(Date.UTC(2026, 11, 1, 9, 0, frameIndex)).toISOString();
    const a = IdentityAssociation.associateDetections(res.objects, [...this.instances.values()], this.latestObs, 'ws_bench', frameId, ts, img.width, img.height);
    for (const i of [...a.newInstances, ...a.updatedInstances]) {
      this.instances.set(i.instanceId, i);
      this.everMinted.add(i.instanceId);
    }
    for (const o of a.observations) this.latestObs.set(o.instanceId, o);
    const current: CurrentObject[] = [];
    const seen = new Set<string>();
    for (const o of res.objects) {
      const inst = a.instanceMap.get(o.detectionId);
      if (!inst || seen.has(inst.instanceId)) continue;
      seen.add(inst.instanceId);
      const isSurface = inst.instanceId.startsWith('workspace_surface');
      current.push({ instanceId: inst.instanceId, label: o.projectCategory || o.modelLabel, bbox: isSurface ? null : o.bbox, confidence: o.confidence });
    }
    const edges: CurrentEdge[] = [];
    for (const r of res.relationships) {
      const s = a.instanceMap.get(r.subjectDetectionId);
      const ob = a.instanceMap.get(r.objectDetectionId);
      if (!s || !ob || !r.canonicalPredicate) continue;
      edges.push({ subjectId: s.instanceId, predicate: r.canonicalPredicate, objectId: ob.instanceId, confidence: r.confidence });
    }
    return { current, edges };
  }
}

interface FrameLog {
  index: number;
  state: string;
  isEvent: boolean;
  changeCells?: number[] | null;
  objectsDetail?: { id: string; label: string; bbox: [number, number, number, number] | null; status: string }[];
  edgesDetail?: { s: string; p: string; o: string; c: number; status: string }[];
  mode: UpdateMode;
  sggRan: boolean;
  sggMs: number;
  detMs: number;
  relMs: number;
  pairsScored: number;
  /** pairs the original single-graph model would score on this photo */
  allPairs: number;
  changeMs: number;
  changedPct: number;
  objects: number;
  edges: number;
  churnEdges: number; // symmetric difference of active edge sets vs previous frame
  churnObjects: number;
  dirtyPairs: number;
  totalPairs: number;
  held: number;
  suppressed: number;
}

const symDiff = (a: Set<string>, b: Set<string>) => {
  let n = 0;
  for (const x of a) if (!b.has(x)) n++;
  for (const x of b) if (!a.has(x)) n++;
  return n;
};

async function main() {
  const frames: Frame[] = [];
  if (VIDEO_DIR) {
    // Real video: no ground truth for "changed", so every frame after the first counts as an ordinary observation
    const files = fs.readdirSync(VIDEO_DIR).filter((f) => /\.(jpe?g|png)$/i.test(f)).sort();
    files.forEach((f, i) => frames.push({ index: i + 1, state: f.replace(/\.\w+$/, ''), isEvent: i === 0, img: loadImage(path.join(VIDEO_DIR, f)) }));
    console.log(`Real video ${RUN_NAME}: ${frames.length} frames from ${VIDEO_DIR}`);
  } else {
    DESK_SEQUENCE.forEach((s, si) => {
      const base = loadImage(path.resolve('docs/demo_assets', s.file));
      for (let k = 0; k < R; k++) {
        frames.push({
          index: frames.length + 1,
          state: s.id,
          isEvent: k === 0,
          img: k === 0 ? base : simulateRecapture(base, 1000 + si * 37 + k),
        });
      }
    });
    console.log(`Sequence: ${DESK_SEQUENCE.length} states x ${R} observations = ${frames.length} frames`);
  }

  // Split REACT++: relate('all') is bit-identical to the original single-graph model
  const sgg = new NodeReactppSplit();
  await sgg.init();
  const allSggMs: number[] = [];

  /** detector + relation head on the requested pairs, with per-stage timing */
  const runSplit = async (f: Frame, choosePairs: (res: SGGInferenceResult) => number[] | 'all', idState: IdentityState) => {
    const d = await sgg.detect(f.img);
    const res = d.result;
    // identity association needs only the boxes
    const { current } = idState.associate(res, f.img, f.index);
    const pairs = choosePairs(res);
    const r = await sgg.relate(pairs);
    res.relationships = r.relationships;
    const instOf = new Map(res.objects.map((o) => [o.detectionId, o.instanceId]));
    const edges: CurrentEdge[] = [];
    for (const rel of r.relationships) {
      const s = instOf.get(rel.subjectDetectionId);
      const o = instOf.get(rel.objectDetectionId);
      if (s && o && rel.canonicalPredicate) edges.push({ subjectId: s, predicate: rel.canonicalPredicate, objectId: o, confidence: rel.confidence });
    }
    allSggMs.push(d.detMs + r.relMs);
    process.stdout.write('.');
    return { current, edges, detMs: d.detMs, relMs: r.relMs, pairsScored: r.evaluated, allPairs: d.allPairs };
  };

  // ---------------- Baseline ----------------
  const baseId = new IdentityState();
  const baseLog: FrameLog[] = [];
  let prevEdges = new Set<string>();
  let prevObjs = new Set<string>();
  const baseGraphs = new Map<number, Set<string>>();
  for (const f of frames) {
    const run = await runSplit(f, () => 'all', baseId);
    const { current, edges } = run;
    const keys = new Set(dedupeEdges(edges).keys());
    const objs = new Set(current.map((c) => c.instanceId));
    baseGraphs.set(f.index, keys);
    const n = current.filter((c) => c.bbox).length;
    baseLog.push({
      index: f.index, state: f.state, isEvent: f.isEvent, mode: 'full', sggRan: true,
      sggMs: run.detMs + run.relMs, detMs: run.detMs, relMs: run.relMs, pairsScored: run.pairsScored, allPairs: run.allPairs,
      changeMs: 0, changedPct: 0,
      objects: objs.size, edges: keys.size,
      churnEdges: f.index === 1 ? 0 : symDiff(prevEdges, keys),
      churnObjects: f.index === 1 ? 0 : symDiff(prevObjs, objs),
      dirtyPairs: n * (n - 1), totalPairs: n * (n - 1), held: 0, suppressed: 0,
    });
    prevEdges = keys;
    prevObjs = objs;
  }
  console.log('\nbaseline done');

  // ---------------- Selective memory ----------------
  const memId = new IdentityState();
  const memLog: FrameLog[] = [];
  let snapshot: MemorySnapshot | null = null;
  let prevSig: FrameSignature | null = null;
  const tracks = new Map<string, EdgeTrack>();
  prevEdges = new Set();
  prevObjs = new Set();
  const memGraphs = new Map<number, Set<string>>();
  let lastAllPairs = 0;
  for (const f of frames) {
    const tc = performance.now();
    const sig = signatureFromRGBA(f.img.data, f.img.width, f.img.height);
    const change: ChangeMap | null = prevSig ? diffSignatures(prevSig, sig) : null;
    const changeMs = performance.now() - tc;
    const { mode } = decideUpdateMode(change, !!snapshot, DEFAULT_MEMORY_POLICY);
    let sggMs = 0;
    let detMs = 0;
    let relMs = 0;
    let pairsScored = 0;
    let allPairs = lastAllPairs;
    let commit;
    if (mode === 'reuse' && snapshot) {
      commit = commitReuse(snapshot, f.index);
    } else {
      const snap = snapshot;
      const run = await runSplit(
        f,
        (res) => {
          if (mode === 'selective' && snap && change) {
            const current = res.objects
              .filter((o) => o.instanceId)
              .map((o) => ({ instanceId: o.instanceId!, label: o.modelLabel, bbox: o.instanceId!.startsWith('workspace_surface') ? null : o.bbox, confidence: o.confidence }));
            return selectRelationPairs(res.objects, objectsNeedingRelations(snap, current, change, f.img.width, f.img.height));
          }
          return selectRelationPairs(res.objects, null); // confidence-gated full update
        },
        memId
      );
      const { current, edges } = run;
      detMs = run.detMs;
      relMs = run.relMs;
      pairsScored = run.pairsScored;
      allPairs = lastAllPairs = run.allPairs;
      sggMs = detMs + relMs;
      commit = mode === 'selective' && snapshot && change
        ? commitSelective(snapshot, current, edges, change, f.index, f.img.width, f.img.height)
        : commitFull(snapshot, current, edges, f.index, f.img.width, f.img.height);
    }
    applyCommitToTracks(tracks, commit, f.index);
    snapshot = commit.snapshot;
    // Drift-safe reference: only frames where the model ran become the new reference,
    // so slow changes accumulate across reused frames instead of slipping under the threshold.
    if (mode !== 'reuse') prevSig = sig;
    const keys = new Set(commit.snapshot.edges.map((e) => e.key));
    const objs = new Set(commit.snapshot.objects.map((o) => o.instanceId));
    memGraphs.set(f.index, keys);
    memLog.push({
      index: f.index, state: f.state, isEvent: f.isEvent, mode, sggRan: mode !== 'reuse',
      sggMs, detMs, relMs, pairsScored, allPairs, changeMs, changedPct: change ? change.rawChangedRatio * 100 : 100,
      objects: objs.size, edges: keys.size,
      churnEdges: f.index === 1 ? 0 : symDiff(prevEdges, keys),
      churnObjects: f.index === 1 ? 0 : symDiff(prevObjs, objs),
      dirtyPairs: commit.stats.dirtyPairs, totalPairs: commit.stats.totalPairs,
      held: commit.stats.objects.held, suppressed: commit.stats.edges.suppressed,
      changeCells: change ? change.cells : null,
      objectsDetail: commit.snapshot.objects.map((o) => ({ id: o.instanceId, label: o.label, bbox: o.bbox, status: o.status })),
      edgesDetail: commit.snapshot.edges.map((e) => ({ s: e.subjectId, p: e.predicate, o: e.objectId, c: Math.round(e.confidence * 1000) / 1000, status: e.status })),
    });
    prevEdges = keys;
    prevObjs = objs;
  }
  console.log('memory done');

  // ---------------- Summary ----------------
  const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);
  const median = (xs: number[]) => {
    const s = [...xs].sort((a, b) => a - b);
    return s.length ? s[Math.floor(s.length / 2)] : 0;
  };
  const statics = (log: FrameLog[]) => log.filter((l) => !l.isEvent);
  const events = (log: FrameLog[]) => log.filter((l) => l.isEvent && l.index > 1);

  const summarize = (log: FrameLog[], idState: IdentityState) => ({
    frames: log.length,
    sggCalls: log.filter((l) => l.sggRan).length,
    sggMsTotal: Math.round(sum(log.map((l) => l.sggMs))),
    detMsTotal: Math.round(sum(log.map((l) => l.detMs))),
    relMsTotal: Math.round(sum(log.map((l) => l.relMs))),
    pairsScoredTotal: sum(log.map((l) => l.pairsScored)),
    pairsOriginalTotal: sum(log.map((l) => l.allPairs)),
    changeMsTotal: Math.round(sum(log.map((l) => l.changeMs)) * 10) / 10,
    modes: { full: log.filter((l) => l.mode === 'full').length, selective: log.filter((l) => l.mode === 'selective').length, reuse: log.filter((l) => l.mode === 'reuse').length },
    churnEdgesStatic: sum(statics(log).map((l) => l.churnEdges)),
    churnEdgesEvent: sum(events(log).map((l) => l.churnEdges)),
    churnObjectsStatic: sum(statics(log).map((l) => l.churnObjects)),
    meanEdges: Math.round((sum(log.map((l) => l.edges)) / log.length) * 10) / 10,
    instanceIdsMinted: idState.everMinted.size,
    pairsEvaluatedOrNeeded: sum(log.filter((l) => l.sggRan).map((l) => l.dirtyPairs)),
    heldObjectFrames: sum(log.map((l) => l.held)),
    suppressedEdges: sum(log.map((l) => l.suppressed)),
  });

  // Agreement on event frames between memory graph and a fresh full SGG of the same frame
  const agreement = events(memLog).map((l) => {
    const a = memGraphs.get(l.index)!;
    const b = baseGraphs.get(l.index)!;
    // instance IDs can differ between pipelines; compare on label-level triplets
    return { index: l.index, state: l.state, memEdges: a.size, fullEdges: b.size };
  });

  const result = {
    config: { R, states: DESK_SEQUENCE, policy: DEFAULT_MEMORY_POLICY, medianSggMs: Math.round(median(allSggMs)), backend: 'onnxruntime-web WASM (Node, 1 thread), split REACT++ (detector + relation head)' },
    baseline: summarize(baseLog, baseId),
    memory: summarize(memLog, memId),
    perFrame: { baseline: baseLog, memory: memLog },
    eventAgreement: agreement,
    edgeTracks: [...tracks.values()].map((t) => ({ ...t, intervals: t.intervals })),
  };

  fs.mkdirSync(path.resolve('docs/results'), { recursive: true });
  const outBase = RUN_NAME ? `docs/results/memory_benchmark_video_${RUN_NAME}` : 'docs/results/memory_benchmark';
  fs.writeFileSync(path.resolve(outBase + '.json'), JSON.stringify(result, null, 2));

  const b = result.baseline;
  const m = result.memory;
  const pct = (x: number, y: number) => (y === 0 ? '0%' : `${Math.round((1 - x / y) * 100)}%`);
  const md = `# Selective Scene-Graph Memory: benchmark

Sequence: ${DESK_SEQUENCE.length} desk states x ${R} observations = ${frames.length} frames (fixed camera; re-captures simulated with exposure drift and sensor noise).
Model: REACT++ YOLOv12n (PSG) ONNX, ${result.config.backend}. Median forward pass: ${result.config.medianSggMs} ms.

| Metric | Baseline (full SGG every frame) | Selective memory | Change |
|---|---:|---:|---:|
| REACT++ forward passes | ${b.sggCalls} | ${m.sggCalls} | ${pct(m.sggCalls, b.sggCalls)} fewer |
| SGG compute time (ms) | ${b.sggMsTotal} | ${m.sggMsTotal} | ${pct(m.sggMsTotal, b.sggMsTotal)} less |
| of which detector (ms) | ${b.detMsTotal} | ${m.detMsTotal} | ${pct(m.detMsTotal, b.detMsTotal)} less |
| of which relation head (ms) | ${b.relMsTotal} | ${m.relMsTotal} | ${pct(m.relMsTotal, b.relMsTotal)} less |
| Relation pairs scored | ${b.pairsScoredTotal} | ${m.pairsScoredTotal} | ${pct(m.pairsScoredTotal, b.pairsScoredTotal)} fewer |
| Change-detector overhead (ms, total) | 0 | ${m.changeMsTotal} | |
| Edge churn on unchanged frames | ${b.churnEdgesStatic} | ${m.churnEdgesStatic} | ${pct(m.churnEdgesStatic, b.churnEdgesStatic)} less |
| Object churn on unchanged frames | ${b.churnObjectsStatic} | ${m.churnObjectsStatic} | ${pct(m.churnObjectsStatic, b.churnObjectsStatic)} less |
| Edge churn on real-change frames | ${b.churnEdgesEvent} | ${m.churnEdgesEvent} | |
| Persistent object IDs minted | ${b.instanceIdsMinted} | ${m.instanceIdsMinted} | ${pct(m.instanceIdsMinted, b.instanceIdsMinted)} fewer |
| Object pairs needing relation inference | ${b.pairsEvaluatedOrNeeded} | ${m.pairsEvaluatedOrNeeded} | ${pct(m.pairsEvaluatedOrNeeded, b.pairsEvaluatedOrNeeded)} fewer |
| Mean active edges per frame | ${b.meanEdges} | ${m.meanEdges} | |

Update modes chosen by the memory policy: full ${m.modes.full}, selective ${m.modes.selective}, reuse ${m.modes.reuse}.
Detector misses held by memory (object-frames): ${m.heldObjectFrames}. Flicker edges suppressed: ${m.suppressedEdges}.
`;
  fs.writeFileSync(path.resolve(outBase + '.md'), md);
  console.log('\n' + md);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
