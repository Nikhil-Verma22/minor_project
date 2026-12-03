/**
 * Model configuration: SGG checkpoints, inference thresholds, and VLM fallback settings.
 */

export interface ModelVariantConfig {
  id: string;
  name: string;
  path: string;
  sizeBytes: number;
  description: string;
  /** Split export: detector graph and pair-selectable relation-head graph (scripts/onnx/split_reactpp.cjs) */
  detPath?: string;
  relPath?: string;
}

const BASE_URL = (typeof import.meta !== 'undefined' && (import.meta as { env?: { BASE_URL?: string } }).env?.BASE_URL) || '/';

export const SGG_VARIANTS: Record<string, ModelVariantConfig> = {
  yolo12n: {
    id: 'yolo12n',
    name: 'REACT++ YOLOv12n (PSG)',
    path: `${BASE_URL}models/react_pp_yolo12n.onnx`,
    sizeBytes: 45362728,
    description: 'Compact 45.4 MB checkpoint optimized for browser execution',
    detPath: `${BASE_URL}models/react_pp_yolo12n_det.onnx`,
    relPath: `${BASE_URL}models/react_pp_yolo12n_rel.onnx`,
  },
};

export const DEFAULT_THRESHOLDS = {
  boxConfidence: 0.25,
  relationConfidence: 0.05,
  identityAssociationIou: 0.35,
};

export const VLM_CONFIG = {
  modelId: 'executorch-community/SmolVLM-500M-Instruct-ExecuTorch-WebGPU',
  totalPackageSizeMB: 518.2,
  maxContextTokens: 512,
  cacheKeyPrefix: 'smolvlm-execu-v1',
};
