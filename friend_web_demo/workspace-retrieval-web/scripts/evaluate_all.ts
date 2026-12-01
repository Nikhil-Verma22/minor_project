/**
 * Unified evaluation: ablation, threshold sweep, retrieval accuracy and timing, all in ONE session.
 *
 * Every sequence is processed frame by frame. The REACT++ detector runs once per frame (timed), and
 * each configuration then decides whether it "uses" that frame and which pairs it sends to the
 * relation head (each relate call is real and timed). A configuration's model time is the sum of the
 * detector time on frames it ran plus its own relation-head time.
 *
 * Configurations (ablation):
 *   C0 full regeneration     all proposal pairs, every frame (= published REACT++ graph)
 *   C1 split only            confident pairs, every frame, no memory
 *   C2 split + smoothing     C1 + hysteresis filter (object / relation shown if seen in >= 2 of last 3 frames)
 *   C3 gating only           change gate (reuse on static frames); on change: confident pairs, full replace
 *   C4 full method           gate + pair-selective relation head + selective commit rules
 *   C5 full + small-object   C4 with the connected-region trigger (minRegionCells = 3)
 * plus a sweep of C4 over reuseBelow and minRegionCells.
 *
 * Retrieval (desk sequence, hand-labelled GT in retrieval_gt.ts): at every frame, for each GT object,
 *   "Where is the <object>?" is correct when the system's current state contains an instance with a
 *   matching label whose box centre lies in the GT box; for absent objects (phone outside S4) it is
 *   correct when the system reports none.
 *
 * Usage: npx tsx scripts/evaluate_all.ts
 * Output: docs/results/evaluation.json and evaluation.md
 */
import fs from 'fs';
import os from 'os';
import path from 'path';
import { loadImage, simulateRecapture, RGBAImage } from './lib/nodeImage';
import { NodeReactppSplit } from './lib/nodeSgg';
import { DESK_SEQUENCE } from './sequence';
import { DESK_GT, centreInside, Box } from './retrieval_gt';
import { leaveSequence, smallObjectSequence, MUG_BOX_S4 } from './composite_sequences';
import { signatureFromRGBA, diffSignatures, FrameSignature } from '../src/memory/changeDetector';
import {
  decideUpdateMode, commitFull, commitSelective, commitReuse, dedupeEdges,
  MemorySnapshot, CurrentObject, CurrentEdge, MemoryPolicy, DEFAULT_MEMORY_POLICY,
  objectsNeedingRelations, selectRelationPairs,
} from '../src/memory/selectiveMemory';
import { IdentityAssociation } from '../src/memory/identityAssociation';
import { extractVisualDescriptorFromImageData } from '../src/utils/visualDescriptor';
import { PersistentObjectInstance, ObjectObservation } from '../src/memory/memoryTypes';
import { SGGInferenceResult, SGGObjectDetection } from '../src/models/sgg/SGGEngine';

interface Frame { index: number; state: number; isEvent: boolean; img: RGBAImage; label?: string; mugBox?: Box | null; smallMove?: boolean }
interface Seq { name: string; frames: Frame[]; gt: boolean; staticKnown: boolean; kind?: 'leave' | 'small' }

class IdentityState {
  instances = new Map<string, PersistentObjectInstance>();
  latestObs = new Map<string, ObjectObservation>();
  associate(objs: SGGObjectDetection[], img: RGBAImage, frameIndex: number) {
    for (const o of objs) o.visualDescriptor = extractVisualDescriptorFromImageData(img.data, img.width, img.height, o.bbox);
    const ts = new Date(Date.UTC(2026, 11, 1, 9, 0, frameIndex)).toISOString();
    const a = IdentityAssociation.associateDetections(objs, [...this.instances.values()], this.latestObs, 'ws_eval', `f${frameIndex}`, ts, img.width, img.height);
    for (const i of [...a.newInstances, ...a.updatedInstances]) this.instances.set(i.instanceId, i);
    for (const o of a.observations) this.latestObs.set(o.instanceId, o);
    const current: CurrentObject[] = [];
    const seen = new Set<string>();
    for (const o of objs) {
      const inst = a.instanceMap.get(o.detectionId);
      if (!inst || seen.has(inst.instanceId)) continue;
      seen.add(inst.instanceId);
      o.instanceId = inst.instanceId;
      current.push({ instanceId: inst.instanceId, label: o.projectCategory || o.modelLabel, bbox: inst.instanceId.startsWith('workspace_surface') ? null : o.bbox, confidence: o.confidence });
    }
    return current;
  }
}

type View = { objects: { id: string; label: string; bbox: Box | null }[]; edges: Set<string> };

interface ConfigState {
  name: string;
  kind: 'full' | 'split' | 'smooth' | 'gate' | 'memory';
  policy: MemoryPolicy;
  id: IdentityState;
  snapshot: MemorySnapshot | null;
  ref: FrameSignature | null;
  history: View[]; // for smoothing
  // metrics
  runs: number; detMs: number; relMs: number; pairs: number;
  churnRelStatic: number; churnObjStatic: number; churnRelAll: number; churnObjAll: number;
  prev: View | null;
  frameLog: any[];
  ranThisFrame: boolean; frameMode: string; frameDet: number; frameRel: number; framePairs: number; frameChange: any;
  grounded: string | null; lastBox: Map<string, Box>;
  leave: { presentOk: number; presentN: number; lastSeenOk: number; lastSeenN: number; sameIdOnReturn: number; returnN: number };
  small: { caught: number; moves: number; staticRuns: number; staticN: number };
  retrieval: { correct: number; total: number; byObject: Record<string, { correct: number; total: number }> };
}

function makeConfig(name: string, kind: ConfigState['kind'], policy: Partial<MemoryPolicy> = {}): ConfigState {
  return {
    name, kind, policy: { ...DEFAULT_MEMORY_POLICY, ...policy }, id: new IdentityState(), snapshot: null, ref: null, history: [],
    runs: 0, detMs: 0, relMs: 0, pairs: 0, churnRelStatic: 0, churnObjStatic: 0, churnRelAll: 0, churnObjAll: 0, prev: null, frameLog: [],
    ranThisFrame: false, frameMode: '', frameDet: 0, frameRel: 0, framePairs: 0, frameChange: null,
    grounded: null, lastBox: new Map(), leave: { presentOk: 0, presentN: 0, lastSeenOk: 0, lastSeenN: 0, sameIdOnReturn: 0, returnN: 0 }, small: { caught: 0, moves: 0, staticRuns: 0, staticN: 0 },
    retrieval: { correct: 0, total: 0, byObject: {} },
  };
}

const symDiff = (a: Set<string>, b: Set<string>) => { let n = 0; for (const x of a) if (!b.has(x)) n++; for (const x of b) if (!a.has(x)) n++; return n; };
const median = (xs: number[]) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[Math.floor(s.length / 2)] : 0; };
const quant = (xs: number[], q: number) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[Math.min(s.length - 1, Math.floor(q * s.length))] : 0; };

function edgesFromRels(rels: SGGInferenceResult['relationships'], objs: SGGObjectDetection[]): CurrentEdge[] {
  const inst = new Map(objs.map((o) => [o.detectionId, o.instanceId]));
  const out: CurrentEdge[] = [];
  for (const r of rels) {
    const s = inst.get(r.subjectDetectionId);
    const o = inst.get(r.objectDetectionId);
    if (s && o && r.canonicalPredicate) out.push({ subjectId: s, predicate: r.canonicalPredicate, objectId: o, confidence: r.confidence });
  }
  return out;
}

async function main() {
  const desk = (R: number): Frame[] => {
    const fr: Frame[] = [];
    DESK_SEQUENCE.forEach((s, si) => {
      const base = loadImage(path.resolve('docs/demo_assets', s.file));
      for (let k = 0; k < R; k++) fr.push({ index: fr.length + 1, state: si, isEvent: k === 0, img: k === 0 ? base : simulateRecapture(base, 1000 + si * 37 + k) });
    });
    return fr;
  };
  const video = (dir: string): Frame[] =>
    fs.readdirSync(dir).filter((f) => /\.jpe?g$/i.test(f)).sort().map((f, i) => ({ index: i + 1, state: -1, isEvent: i === 0, img: loadImage(path.join(dir, f)) }));

  const seqs: Seq[] = [
    { name: 'deskA', frames: desk(5), gt: true, staticKnown: true },
    { name: 'deskB', frames: desk(1), gt: true, staticKnown: true },
    { name: 'video_overhead', frames: video('D:/sttran/frames/phone'), gt: false, staticKnown: false },
    { name: 'video_coffee', frames: video('D:/sttran/frames/coffee'), gt: false, staticKnown: false },
    { name: 'composite_leave', frames: leaveSequence().map((x) => ({ ...x, state: -1 })), gt: false, staticKnown: true, kind: 'leave' },
    { name: 'composite_small', frames: smallObjectSequence().map((x) => ({ ...x, state: -1 })), gt: false, staticKnown: true, kind: 'small' },
  ];

  const sgg = new NodeReactppSplit();
  await sgg.init();
  // warm-up so the first timed frame is not penalised
  await sgg.detect(seqs[0].frames[0].img);
  await sgg.relate('all');

  const results: any = { machine: { cpu: os.cpus()[0].model, threads: 1, backend: 'onnxruntime-web WASM (Node), 1 thread', date: new Date().toISOString() }, sequences: {} };

  for (const seq of seqs) {
    const configs: ConfigState[] = [
      makeConfig('C0 full regeneration', 'full'),
      makeConfig('C1 split only (confident pairs)', 'split'),
      makeConfig('C2 split + smoothing filter', 'smooth'),
      makeConfig('C3 change gating only', 'gate'),
      makeConfig('C4 full method', 'memory'),
      makeConfig('C5 full method + small-object trigger', 'memory', { minRegionCells: 3 }),
    ];
    // sweep (desk A and overhead video only)
    if (seq.name === 'deskA' || seq.name === 'video_overhead') {
      for (const rb of [0.0025, 0.005, 0.02, 0.04]) configs.push(makeConfig(`sweep reuseBelow=${rb * 100}%`, 'memory', { reuseBelow: rb }));
      for (const mr of [2, 4, 6]) configs.push(makeConfig(`sweep minRegionCells=${mr}`, 'memory', { minRegionCells: mr }));
      for (const dc of [0.1, 0.5]) configs.push(makeConfig(`sweep dirtyCoverage=${dc}`, 'memory', { dirtyCoverage: dc }));
    }
    const detTimes: number[] = [];
    const relAllTimes: number[] = [];

    for (const f of seq.frames) {
      const sig = signatureFromRGBA(f.img.data, f.img.width, f.img.height);
      const d = await sgg.detect(f.img);
      detTimes.push(d.detMs);

      for (const c of configs) {
        let view: View;
        c.ranThisFrame = false; c.frameDet = 0; c.frameRel = 0; c.framePairs = 0; c.frameChange = null; c.frameMode = 'full';
        if (c.kind === 'full' || c.kind === 'split' || c.kind === 'smooth') {
          const objs = structuredClone(d.result.objects);
          const current = c.id.associate(objs, f.img, f.index);
          const pairs = c.kind === 'full' ? 'all' : selectRelationPairs(objs, null);
          const r = await sgg.relate(pairs);
          if (c.kind === 'full') relAllTimes.push(r.relMs);
          c.runs++; c.detMs += d.detMs; c.relMs += r.relMs; c.pairs += r.evaluated;
          c.ranThisFrame = true; c.frameDet = d.detMs; c.frameRel = r.relMs; c.framePairs = r.evaluated;
          const edges = [...dedupeEdges(edgesFromRels(r.relationships, objs)).keys()];
          view = { objects: current.map((o) => ({ id: o.instanceId, label: o.label, bbox: o.bbox })), edges: new Set(edges) };
          if (c.kind === 'smooth') {
            c.history.push(view);
            if (c.history.length > 3) c.history.shift();
            const objCount = new Map<string, number>();
            const edgeCount = new Map<string, number>();
            for (const h of c.history) {
              for (const o of h.objects) objCount.set(o.id, (objCount.get(o.id) || 0) + 1);
              for (const e of h.edges) edgeCount.set(e, (edgeCount.get(e) || 0) + 1);
            }
            const need = Math.min(2, c.history.length);
            const lastSeen = new Map<string, View['objects'][number]>();
            for (const h of c.history) for (const o of h.objects) lastSeen.set(o.id, o);
            view = {
              objects: [...lastSeen.values()].filter((o) => (objCount.get(o.id) || 0) >= need),
              edges: new Set([...edgeCount.entries()].filter(([, n]) => n >= need).map(([k]) => k)),
            };
          }
        } else {
          const change = c.ref ? diffSignatures(c.ref, sig) : null;
          const { mode } = decideUpdateMode(change, Boolean(c.snapshot), c.policy);
          c.frameMode = mode; c.frameChange = change;
          let commit;
          if (mode === 'reuse' && c.snapshot) {
            commit = commitReuse(c.snapshot, f.index);
          } else {
            const objs = structuredClone(d.result.objects);
            const current = c.id.associate(objs, f.img, f.index);
            let pairs: number[];
            if (c.kind === 'memory' && mode === 'selective' && c.snapshot && change) {
              pairs = selectRelationPairs(objs, objectsNeedingRelations(c.snapshot, current, change, f.img.width, f.img.height, c.policy));
            } else pairs = selectRelationPairs(objs, null);
            const r = await sgg.relate(pairs);
            c.runs++; c.detMs += d.detMs; c.relMs += r.relMs; c.pairs += r.evaluated;
            c.ranThisFrame = true; c.frameDet = d.detMs; c.frameRel = r.relMs; c.framePairs = r.evaluated;
            const edges = edgesFromRels(r.relationships, objs);
            commit = c.kind === 'memory' && mode === 'selective' && c.snapshot && change
              ? commitSelective(c.snapshot, current, edges, change, f.index, f.img.width, f.img.height, c.policy)
              : commitFull(c.snapshot, current, edges, f.index, f.img.width, f.img.height);
            c.ref = sig; // drift-safe reference: only frames where the model ran
          }
          if (!c.ref) c.ref = sig;
          c.snapshot = commit.snapshot;
          view = { objects: commit.snapshot.objects.map((o) => ({ id: o.instanceId, label: o.label, bbox: o.bbox })), edges: new Set(commit.snapshot.edges.map((e) => e.key)) };
        }

        // churn
        if (c.prev) {
          const rel = symDiff(c.prev.edges, view.edges);
          const obj = symDiff(new Set(c.prev.objects.map((o) => o.id)), new Set(view.objects.map((o) => o.id)));
          c.churnRelAll += rel; c.churnObjAll += obj;
          if (seq.staticKnown && !f.isEvent) { c.churnRelStatic += rel; c.churnObjStatic += obj; }
        }
        // per-frame log (figures) for C0 and C4
        const relChurn = c.prev ? symDiff(c.prev.edges, view.edges) : 0;
        const objChurn = c.prev ? symDiff(new Set(c.prev.objects.map((o) => o.id)), new Set(view.objects.map((o) => o.id))) : 0;
        if (c.name.startsWith('C0') || c.name.startsWith('C4')) {
          const snapObjs = c.snapshot && (c.kind === 'memory') ? c.snapshot.objects : null;
          c.frameLog.push({
            index: f.index, state: f.state >= 0 ? DESK_SEQUENCE[f.state].id : String(f.index), isEvent: f.isEvent, mode: c.frameMode, sggRan: c.ranThisFrame,
            sggMs: c.frameDet + c.frameRel, detMs: c.frameDet, relMs: c.frameRel, pairsScored: c.framePairs,
            changedPct: c.frameChange ? c.frameChange.rawChangedRatio * 100 : 100, changeCells: c.frameChange ? c.frameChange.cells : null,
            churnEdges: relChurn, churnObjects: objChurn,
            objectsDetail: snapObjs ? snapObjs.map((o) => ({ id: o.instanceId, label: o.label, bbox: o.bbox, status: o.status })) : view.objects.map((o) => ({ id: o.id, label: o.label, bbox: o.bbox, status: 'new' })),
          });
        }
        c.prev = view;

        // leave / return: presence, last-seen location, identity on return
        if (seq.kind === 'leave') {
          for (const o of view.objects) if (o.bbox) c.lastBox.set(o.id, o.bbox as Box);
          if (!c.grounded) c.grounded = view.objects.find((o) => o.label === 'cup' && o.bbox && centreInside(o.bbox as Box, MUG_BOX_S4))?.id || null;
          const present = view.objects.some((o) => o.label === 'cup' && o.bbox && centreInside(o.bbox as Box, MUG_BOX_S4));
          c.leave.presentN++; if (present === Boolean(f.mugBox)) c.leave.presentOk++;
          if (!f.mugBox) {
            c.leave.lastSeenN++;
            const lb = c.grounded ? c.lastBox.get(c.grounded) : undefined;
            if (lb && centreInside(lb, MUG_BOX_S4)) c.leave.lastSeenOk++;
          }
          if (f.label === 'mug returned') {
            c.leave.returnN++;
            if (c.grounded && view.objects.some((o) => o.id === c.grounded && o.bbox && centreInside(o.bbox as Box, MUG_BOX_S4))) c.leave.sameIdOnReturn++;
          }
        }
        // small object: did the system update on the frames where it moved?
        if (seq.kind === 'small' && f.index > 1) {
          if (f.smallMove) { c.small.moves++; if (c.ranThisFrame) c.small.caught++; }
          else if (!f.isEvent) { c.small.staticN++; if (c.ranThisFrame) c.small.staticRuns++; }
        }

        // retrieval
        if (seq.gt) {
          for (const g of DESK_GT) {
            const gtBox = g.boxes[f.state];
            const cands = view.objects.filter((o) => o.bbox && g.labels.includes(o.label));
            const ok = gtBox ? cands.some((o) => centreInside(o.bbox as Box, gtBox)) : cands.length === 0;
            c.retrieval.total++; if (ok) c.retrieval.correct++;
            const b = (c.retrieval.byObject[g.name] ||= { correct: 0, total: 0 });
            b.total++; if (ok) b.correct++;
          }
        }
      }
      process.stdout.write('.');
    }

    results.sequences[seq.name] = {
      frames: seq.frames.length,
      detectorMsPerFrame: { median: Math.round(median(detTimes)), p25: Math.round(quant(detTimes, 0.25)), p75: Math.round(quant(detTimes, 0.75)) },
      relationHeadAllPairsMs: { median: Math.round(median(relAllTimes)), p25: Math.round(quant(relAllTimes, 0.25)), p75: Math.round(quant(relAllTimes, 0.75)) },
      configs: configs.map((c) => ({
        name: c.name, runs: c.runs,
        modelS: +((c.detMs + c.relMs) / 1000).toFixed(2), detS: +(c.detMs / 1000).toFixed(2), relS: +(c.relMs / 1000).toFixed(3),
        pairs: c.pairs,
        churnRelStatic: c.churnRelStatic, churnObjStatic: c.churnObjStatic, churnRelAll: c.churnRelAll, churnObjAll: c.churnObjAll,
        leave: seq.kind === 'leave' ? c.leave : undefined,
        small: seq.kind === 'small' ? c.small : undefined,
        retrieval: seq.gt ? { acc: +(c.retrieval.correct / c.retrieval.total).toFixed(3), correct: c.retrieval.correct, total: c.retrieval.total, byObject: c.retrieval.byObject } : null,
      })),
    };
    // per-frame logs in the format the figure scripts read
    const logFile = ({ deskA: 'memory_benchmark_R5', video_overhead: 'memory_benchmark_video_phone', video_coffee: 'memory_benchmark_video_coffee' } as Record<string, string>)[seq.name];
    if (logFile) fs.writeFileSync(path.resolve('docs/results/' + logFile + '.json'), JSON.stringify({ source: 'scripts/evaluate_all.ts (same session as evaluation.json)', perFrame: { baseline: configs[0].frameLog, memory: configs[4].frameLog } }, null, 1));
    console.log(`\n${seq.name} done`);
  }

  fs.writeFileSync(path.resolve('docs/results/evaluation.json'), JSON.stringify(results, null, 1));
  const lines: string[] = [`# Unified evaluation (${results.machine.cpu}, ${results.machine.backend})\n`];
  for (const [name, s] of Object.entries<any>(results.sequences)) {
    lines.push(`## ${name} (${s.frames} frames; detector ${s.detectorMsPerFrame.median} ms/frame [IQR ${s.detectorMsPerFrame.p25}-${s.detectorMsPerFrame.p75}], head on all pairs ${s.relationHeadAllPairsMs.median} ms [${s.relationHeadAllPairsMs.p25}-${s.relationHeadAllPairsMs.p75}])\n`);
    lines.push('| Config | Runs | Model s | Det s | Head s | Pairs | Rel churn (static / all) | Obj churn (static / all) | Retrieval | Leave: present / last-seen / same ID | Small: caught / static runs |');
    lines.push('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|');
    for (const c of s.configs) lines.push(`| ${c.name} | ${c.runs} | ${c.modelS} | ${c.detS} | ${c.relS} | ${c.pairs} | ${c.churnRelStatic} / ${c.churnRelAll} | ${c.churnObjStatic} / ${c.churnObjAll} | ${c.retrieval ? `${(c.retrieval.acc * 100).toFixed(1)}% (${c.retrieval.correct}/${c.retrieval.total})` : '-'} | ${c.leave ? `${c.leave.presentOk}/${c.leave.presentN} / ${c.leave.lastSeenOk}/${c.leave.lastSeenN} / ${c.leave.sameIdOnReturn}/${c.leave.returnN}` : '-'} | ${c.small ? `${c.small.caught}/${c.small.moves} / ${c.small.staticRuns}/${c.small.staticN}` : '-'} |`);
    lines.push('');
  }
  fs.writeFileSync(path.resolve('docs/results/evaluation.md'), lines.join('\n'));
  console.log(lines.join('\n'));
}

main().catch((e) => { console.error(e); process.exit(1); });
