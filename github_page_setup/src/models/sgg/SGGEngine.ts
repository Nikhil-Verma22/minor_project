/**
 * SGG Engine Interface & Data Contracts.
 */

import { CanonicalPredicate } from '../../config/predicates';
import { VisualCropDescriptor } from '../../utils/visualDescriptor';

export interface SGGObjectDetection {
  detectionId: string;
  instanceId?: string;
  frameId?: string;
  modelLabel: string;
  projectCategory?: string | null;
  bbox: [number, number, number, number]; // [x1, y1, x2, y2]
  confidence: number;
  attributes?: {
    color?: string | null;
    type?: string | null;
  };
  featureRef?: string;
  visualDescriptor?: VisualCropDescriptor;
  associationConfidence?: number;
  associationReason?: string;
  /** Selective-memory status: stable/updated/new were detected, held = kept from memory */
  memoryStatus?: 'stable' | 'updated' | 'new' | 'held';
  /** Index of this box in the model's final `boxes` output (used to address relation pairs) */
  boxIndex?: number;
}

/** Result of the detector stage of a split REACT++ model (no relations yet). */
export interface SGGDetectionStage {
  detectionHandle: string;
  imageWidth: number;
  imageHeight: number;
  objects: SGGObjectDetection[];
  detMs: number;
  preprocessMs: number;
  /** post-NMS proposals the original model pairs up */
  proposals: number;
  /** ordered pairs the original single-graph model scores per photo */
  allPairs: number;
}

export interface SGGRelationStage {
  relationships: SGGRelation[];
  relMs: number;
  pairsEvaluated: number;
}

export interface SGGRelation {
  relationId: string;
  subjectDetectionId: string;
  predicateModelLabel: string;
  canonicalPredicate?: CanonicalPredicate;
  objectDetectionId: string;
  confidence: number;
  source: 'reactpp' | 'vlm' | 'manual' | 'user' | 'memory';
  provisional: boolean;
  frameId?: string;
  /** Selective-memory status when this relation was committed */
  memoryStatus?: 'preserved' | 'reconfirmed' | 'added';
}

export interface SGGInferenceResult {
  frameId: string;
  modelId: string;
  modelVariant: string;
  executionProvider: 'webgpu' | 'wasm' | 'local_service';
  imageWidth: number;
  imageHeight: number;
  objects: SGGObjectDetection[];
  relationships: SGGRelation[];
  timings: {
    preprocessMs: number;
    inferenceMs: number;
    postprocessMs: number;
    totalMs: number;
  };
}

export interface ModelStatus {
  loaded: boolean;
  provider: 'webgpu' | 'wasm' | 'local_service' | 'unavailable';
  variant: string;
  error?: string;
  initTimeMs?: number;
}

export interface ModelInfo {
  name: string;
  variant: string;
  provider: 'webgpu' | 'wasm' | 'local_service';
  objectClassesCount: number;
  relationClassesCount: number;
  inputShape: number[];
}

export interface SGGEngine {
  initialize(): Promise<ModelStatus>;
  infer(
    image: ImageBitmap | HTMLImageElement | HTMLCanvasElement | Blob,
    options?: { boxConf?: number; relConf?: number }
  ): Promise<SGGInferenceResult>;
  getModelInfo(): Promise<ModelInfo>;
  dispose(): Promise<void>;
  /** Split execution (optional): run only the detector */
  supportsPairSelection?(): boolean;
  detect?(image: ImageBitmap | HTMLImageElement | HTMLCanvasElement | Blob): Promise<SGGDetectionStage>;
  /**
   * Run the relation head on chosen ordered pairs of `boxIndex` values ([s0,o0,s1,o1,...]),
   * or on every proposal pair ('all', identical to the single-graph model).
   */
  relate?(detectionHandle: string, pairs: number[] | 'all'): Promise<SGGRelationStage>;
}
