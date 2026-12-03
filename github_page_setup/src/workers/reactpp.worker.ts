/**
 * REACT++ ONNX Web Worker.
 * Handles ONNX Runtime Web sessions and forward passes off the main UI thread.
 *
 * Two execution modes:
 *  - single: the original one-graph export (image -> boxes, rels)
 *  - split:  detector graph (image -> boxes + relation-head inputs) and relation-head
 *            graph (those inputs + a pair list -> rels). The detector's intermediate
 *            tensors stay inside the worker; the main thread only chooses which
 *            object pairs the relation head should score.
 */

import * as ort from 'onnxruntime-web';
import { OPENPSG_OBJ_CLASSES, OPENPSG_REL_CLASSES } from '../config/openpsgVocab';

// Configure local WASM binaries (respecting Vite BASE_URL / GitHub Pages subpath)
const DEFAULT_BASE_URL = (typeof import.meta !== 'undefined' && (import.meta as any).env?.BASE_URL) || '/';
ort.env.wasm.wasmPaths = `${DEFAULT_BASE_URL}ort-dist/`;
const isCrossOriginIsolated = typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated;
ort.env.wasm.numThreads = isCrossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

let session: ort.InferenceSession | null = null; // single-graph model
let detSession: ort.InferenceSession | null = null; // split: detector
let relSession: ort.InferenceSession | null = null; // split: relation head
let objClasses: string[] = OPENPSG_OBJ_CLASSES;
let relClasses: string[] = OPENPSG_REL_CLASSES;
let activeProvider: 'webgpu' | 'wasm' = 'wasm';

/** Outputs of the latest detector run, kept for the follow-up RELATE call. */
let lastDetection: { id: string; outputs: ort.InferenceSession.OnnxValueMapType; keptProposals: number[] } | null = null;

self.onerror = (e) => {
  console.error('[REACT++ Worker] Global error in worker:', e);
};

async function createSession(path: string, epList: string[]): Promise<ort.InferenceSession> {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Failed to fetch model from ${path}: HTTP ${response.status}`);
  const buf = await response.arrayBuffer();
  try {
    const s = await ort.InferenceSession.create(buf, { executionProviders: epList, graphOptimizationLevel: 'all' });
    activeProvider = epList.includes('webgpu') ? 'webgpu' : 'wasm';
    return s;
  } catch (gpuErr) {
    console.warn('[REACT++ Worker] Preferred provider failed, falling back to WASM:', gpuErr);
    activeProvider = 'wasm';
    return ort.InferenceSession.create(buf, { executionProviders: ['wasm'] });
  }
}

function readVocab(s: ort.InferenceSession) {
  try {
    const meta = (s as any).metadata || (s as any).handler?.metadata;
    const customMeta = meta?.customMetadata || {};
    if (customMeta.obj_classes) objClasses = JSON.parse(customMeta.obj_classes);
    if (customMeta.rel_classes) relClasses = JSON.parse(customMeta.rel_classes);
  } catch (metaErr) {
    console.warn('[REACT++ Worker] Could not parse custom metadata, using fallback vocabularies:', metaErr);
  }
}

async function runRelationHead(pairs: ort.Tensor): Promise<ort.Tensor> {
  if (!relSession || !lastDetection) throw new Error('No detector output available for the relation head');
  const feeds: Record<string, ort.Tensor> = {};
  for (const n of relSession.inputNames) {
    feeds[n] = n === 'pairs' ? pairs : (lastDetection.outputs[n] as ort.Tensor);
  }
  const out = await relSession.run(feeds);
  return out['rels'] as ort.Tensor;
}

self.onmessage = async (e: MessageEvent) => {
  const { id, type, payload } = e.data;

  try {
    switch (type) {
      case 'INIT': {
        const { modelPath, detModelPath, relModelPath, wasmPaths, preferredProvider } = payload;
        if (wasmPaths) {
          ort.env.wasm.wasmPaths = wasmPaths;
        }
        const startTime = performance.now();

        let epList: string[] = ['wasm'];
        if (preferredProvider === 'webgpu' && 'gpu' in navigator && (navigator as any).gpu) {
          try {
            const adapter = await (navigator as any).gpu.requestAdapter();
            if (adapter) epList = ['webgpu', 'wasm'];
          } catch {
            epList = ['wasm'];
          }
        }

        let split = false;
        if (detModelPath && relModelPath) {
          try {
            detSession = await createSession(detModelPath, epList);
            relSession = await createSession(relModelPath, epList);
            readVocab(detSession);
            split = true;
          } catch (splitErr) {
            console.warn('[REACT++ Worker] Split models unavailable, using single-graph model:', splitErr);
            detSession = null;
            relSession = null;
          }
        }
        if (!split) {
          session = await createSession(modelPath, epList);
          readVocab(session);
        }

        self.postMessage({
          id,
          type: 'INIT_SUCCESS',
          payload: { provider: activeProvider, objClasses, relClasses, initTimeMs: performance.now() - startTime, split },
        });
        break;
      }

      case 'INFER': {
        // Full inference: single graph, or split with ALL pairs (bit-identical to the single graph)
        const { tensorData, dims } = payload;
        const startTime = performance.now();
        const inputTensor = new ort.Tensor('float32', tensorData, dims);
        let boxes: ort.Tensor;
        let rels: ort.Tensor;
        if (session) {
          const results = await session.run({ input: inputTensor });
          boxes = results['boxes'] as ort.Tensor;
          rels = results['rels'] as ort.Tensor;
        } else if (detSession) {
          const det = await detSession.run({ input: inputTensor });
          lastDetection = { id, outputs: det, keptProposals: [] };
          boxes = det['boxes'] as ort.Tensor;
          rels = await runRelationHead(det['pairs'] as ort.Tensor);
        } else {
          throw new Error('REACT++ InferenceSession is not initialized');
        }
        const boxesData = new Float32Array(boxes.data as Float32Array);
        const relsData = new Float32Array(rels.data as Float32Array);
        (self as any).postMessage(
          { id, type: 'INFER_SUCCESS', payload: { boxesData, relsData, inferenceMs: performance.now() - startTime } },
          [boxesData.buffer, relsData.buffer]
        );
        break;
      }

      case 'DETECT': {
        // Split mode, stage 1: detector only. Keeps relation-head inputs in the worker.
        if (!detSession) throw new Error('Split detector not loaded');
        const { tensorData, dims } = payload;
        const t0 = performance.now();
        const det = await detSession.run({ input: new ort.Tensor('float32', tensorData, dims) });
        const detMs = performance.now() - t0;
        const mask = det['keep_mask'].data as unknown as ArrayLike<number | boolean>;
        const keptProposals: number[] = [];
        for (let i = 0; i < mask.length; i++) if (mask[i]) keptProposals.push(i);
        lastDetection = { id, outputs: det, keptProposals };
        const boxesData = new Float32Array(det['boxes'].data as Float32Array);
        (self as any).postMessage(
          {
            id,
            type: 'DETECT_SUCCESS',
            payload: { boxesData, detMs, detectionId: id, proposals: mask.length, allPairs: Number(det['pairs'].dims[0]) },
          },
          [boxesData.buffer]
        );
        break;
      }

      case 'RELATE': {
        // Split mode, stage 2: relation head on chosen pairs of FINAL box indices (or 'all').
        if (!lastDetection || lastDetection.id !== payload.detectionId) throw new Error('Stale or missing detection for RELATE');
        const t0 = performance.now();
        let pairsTensor: ort.Tensor;
        let evaluated: number;
        if (payload.pairs === 'all') {
          pairsTensor = lastDetection.outputs['pairs'] as ort.Tensor;
          evaluated = Number(pairsTensor.dims[0]);
        } else {
          // final box index -> proposal index (the j-th kept proposal)
          const flat: number[] = payload.pairs;
          const kp = lastDetection.keptProposals;
          const big = new BigInt64Array(flat.length);
          for (let i = 0; i < flat.length; i++) big[i] = BigInt(kp[flat[i]]);
          evaluated = flat.length / 2;
          pairsTensor = new ort.Tensor('int64', big, [evaluated, 2]);
        }
        let relsData: Float32Array;
        if (evaluated === 0) {
          relsData = new Float32Array(0);
        } else {
          const rels = await runRelationHead(pairsTensor);
          relsData = new Float32Array(rels.data as Float32Array);
        }
        (self as any).postMessage(
          { id, type: 'RELATE_SUCCESS', payload: { relsData, relMs: performance.now() - t0, pairsEvaluated: evaluated } },
          [relsData.buffer]
        );
        break;
      }

      case 'DISPOSE': {
        session = null;
        detSession = null;
        relSession = null;
        lastDetection = null;
        self.postMessage({ id, type: 'DISPOSE_SUCCESS' });
        break;
      }

      default:
        throw new Error(`Unknown message type: ${type}`);
    }
  } catch (err: any) {
    self.postMessage({
      id,
      type: 'ERROR',
      error: err.message || String(err),
    });
  }
};
