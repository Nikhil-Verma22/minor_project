/**
 * Runs the exact same REACT++ ONNX checkpoint the web app uses, but in Node
 * (onnxruntime-web WASM backend), reusing the app's own postprocessing so the
 * benchmark numbers describe the real pipeline.
 */
import fs from 'fs';
import path from 'path';
import * as ort from 'onnxruntime-web';
import { postprocessReactppOutput } from '../../src/models/sgg/reactppPostprocess';
import { OPENPSG_OBJ_CLASSES, OPENPSG_REL_CLASSES } from '../../src/config/openpsgVocab';
import { DEFAULT_THRESHOLDS } from '../../src/config/modelConfig';
import { SGGInferenceResult } from '../../src/models/sgg/SGGEngine';
import { RGBAImage, letterboxToTensor } from './nodeImage';

const loadSession = (f: string) => {
  const buf = fs.readFileSync(path.resolve(f));
  return ort.InferenceSession.create(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
};

/**
 * Split REACT++ (detector graph + pair-selectable relation head), same as the web worker.
 * relate('all') is bit-identical to the original single-graph model (scripts/onnx/verify_split.ts).
 */
export class NodeReactppSplit {
  private det: ort.InferenceSession | null = null;
  private rel: ort.InferenceSession | null = null;
  private last: { outputs: ort.InferenceSession.OnnxValueMapType; kept: number[]; boxes: Float32Array; lb: any; img: RGBAImage } | null = null;

  async init(): Promise<void> {
    ort.env.wasm.numThreads = 1;
    this.det = await loadSession('public/models/react_pp_yolo12n_det.onnx');
    this.rel = await loadSession('public/models/react_pp_yolo12n_rel.onnx');
  }

  /** Detector stage. Returns objects (with boxIndex) and timing. */
  async detect(img: RGBAImage): Promise<{ result: SGGInferenceResult; detMs: number; allPairs: number }> {
    const lb = letterboxToTensor(img);
    const t0 = performance.now();
    const out = await this.det!.run({ input: new ort.Tensor('float32', lb.tensor, [1, 3, 640, 640]) });
    const detMs = performance.now() - t0;
    const mask = out['keep_mask'].data as unknown as ArrayLike<number | boolean>;
    const kept: number[] = [];
    for (let i = 0; i < mask.length; i++) if (mask[i]) kept.push(i);
    const boxes = new Float32Array(out['boxes'].data as Float32Array);
    const lbr = { canvas: null as any, r: lb.r, padX: lb.padX, padY: lb.padY, newW: lb.newW, newH: lb.newH, origW: lb.origW, origH: lb.origH };
    this.last = { outputs: out, kept, boxes, lb: lbr, img };
    const post = postprocessReactppOutput(boxes, new Float32Array(0), lbr, OPENPSG_OBJ_CLASSES, OPENPSG_REL_CLASSES, {
      boxConf: DEFAULT_THRESHOLDS.boxConfidence,
      relConf: DEFAULT_THRESHOLDS.relationConfidence,
    });
    return {
      result: {
        frameId: 'node', modelId: 'react_pp', modelVariant: 'yolo12n', executionProvider: 'wasm',
        imageWidth: img.width, imageHeight: img.height, objects: post.objects, relationships: [],
        timings: { preprocessMs: 0, inferenceMs: Math.round(detMs), postprocessMs: 0, totalMs: Math.round(detMs) },
      },
      detMs,
      allPairs: Number(out['pairs'].dims[0]),
    };
  }

  /** Relation head on flat [s0,o0,...] final box-index pairs, or 'all' proposal pairs. */
  async relate(pairs: number[] | 'all'): Promise<{ relationships: SGGInferenceResult['relationships']; relMs: number; evaluated: number }> {
    const L = this.last!;
    let pairsT: ort.Tensor;
    if (pairs === 'all') pairsT = L.outputs['pairs'] as ort.Tensor;
    else {
      const big = new BigInt64Array(pairs.length);
      for (let i = 0; i < pairs.length; i++) big[i] = BigInt(L.kept[pairs[i]]);
      pairsT = new ort.Tensor('int64', big, [pairs.length / 2, 2]);
    }
    const evaluated = Number(pairsT.dims[0]);
    if (evaluated === 0) return { relationships: [], relMs: 0, evaluated: 0 };
    const feeds: Record<string, ort.Tensor> = {};
    for (const n of this.rel!.inputNames) feeds[n] = n === 'pairs' ? pairsT : (L.outputs[n] as ort.Tensor);
    const t0 = performance.now();
    const out = await this.rel!.run(feeds);
    const relMs = performance.now() - t0;
    const post = postprocessReactppOutput(L.boxes, out['rels'].data as Float32Array, L.lb, OPENPSG_OBJ_CLASSES, OPENPSG_REL_CLASSES, {
      boxConf: DEFAULT_THRESHOLDS.boxConfidence,
      relConf: DEFAULT_THRESHOLDS.relationConfidence,
    });
    return { relationships: post.relationships, relMs, evaluated };
  }
}

export class NodeReactpp {
  private session: ort.InferenceSession | null = null;
  private objClasses = OPENPSG_OBJ_CLASSES;
  private relClasses = OPENPSG_REL_CLASSES;

  async init(modelPath = path.resolve('public/models/react_pp_yolo12n.onnx')): Promise<void> {
    ort.env.wasm.numThreads = 1;
    const buf = fs.readFileSync(modelPath);
    this.session = await ort.InferenceSession.create(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    try {
      const meta: any = (this.session as any).metadata || (this.session as any).handler?.metadata;
      const custom = meta?.customMetadata || {};
      if (custom.obj_classes) this.objClasses = JSON.parse(custom.obj_classes);
      if (custom.rel_classes) this.relClasses = JSON.parse(custom.rel_classes);
    } catch {
      /* fall back to bundled vocab */
    }
  }

  async infer(img: RGBAImage): Promise<SGGInferenceResult> {
    if (!this.session) throw new Error('NodeReactpp not initialised');
    const t0 = performance.now();
    const lb = letterboxToTensor(img);
    const t1 = performance.now();
    const out = await this.session.run({ input: new ort.Tensor('float32', lb.tensor, [1, 3, 640, 640]) });
    const t2 = performance.now();
    const post = postprocessReactppOutput(
      out['boxes'].data as Float32Array,
      out['rels'].data as Float32Array,
      { canvas: null as any, r: lb.r, padX: lb.padX, padY: lb.padY, newW: lb.newW, newH: lb.newH, origW: lb.origW, origH: lb.origH },
      this.objClasses,
      this.relClasses,
      { boxConf: DEFAULT_THRESHOLDS.boxConfidence, relConf: DEFAULT_THRESHOLDS.relationConfidence }
    );
    const t3 = performance.now();
    return {
      frameId: 'node',
      modelId: 'react_pp',
      modelVariant: 'yolo12n',
      executionProvider: 'wasm',
      imageWidth: img.width,
      imageHeight: img.height,
      objects: post.objects,
      relationships: post.relationships,
      timings: {
        preprocessMs: Math.round(t1 - t0),
        inferenceMs: Math.round(t2 - t1),
        postprocessMs: Math.round(t3 - t2),
        totalMs: Math.round(t3 - t0),
      },
    };
  }
}
