/**
 * Memory Types and Database Record Schemas.
 */

import { CanonicalPredicate } from '../config/predicates';
import { VisualCropDescriptor } from '../utils/visualDescriptor';

export interface WorkspaceRecord {
  workspaceId: string;
  domainId: string;
  name: string;
  createdAt: string;
}

export interface SequenceRecord {
  sequenceId: string;
  workspaceId: string;
  cameraId: string;
  viewpoint: string;
  createdAt: string;
}

export interface FrameRecord {
  frameId: string;
  sequenceId: string;
  workspaceId: string;
  frameIndex: number;
  timestamp: string;
  imageWidth: number;
  imageHeight: number;
  thumbnailDataUrl?: string;
  imageDataUrl?: string;
  filename?: string;
  status?: 'pending' | 'processing' | 'completed' | 'failed';
}

export interface PersistentObjectInstance {
  instanceId: string; // e.g. "laptop_001"
  workspaceId: string;
  categoryId: string; // one of the 39 categories or unmapped raw label
  displayName: string;
  attributes: {
    color: string | null;
    type: string | null;
  };
  firstSeenTimestamp: string;
  lastSeenTimestamp: string;
  firstSeenFrameId: string;
  lastSeenFrameId: string;
  status: 'active' | 'moved' | 'missing' | 'uncertain';
  latestVisualDescriptor?: VisualCropDescriptor;
  latestBbox?: [number, number, number, number];
}

export interface ObjectObservation {
  annotationId: string; // e.g. "ann_0001"
  frameId: string;
  instanceId: string;
  categoryId: string;
  bbox: [number, number, number, number] | null;
  visibility: 'visible' | 'occluded' | 'not_observed';
  attributes: {
    color: string | null;
    type: string | null;
  };
  confidence?: number;
  /** 'memory' = carried forward by the selective memory (reused or held), not re-detected */
  source: 'reactpp' | 'manual' | 'vlm' | 'memory';
  timestamp: string;
  visualDescriptor?: VisualCropDescriptor;
  associationConfidence?: number;
  associationReason?: string;
}

export interface RelationshipFact {
  relationshipId: string; // e.g. "rel_0001"
  frameId: string;
  workspaceId: string;
  subjectId: string; // persistent instanceId
  predicate: CanonicalPredicate;
  objectId: string; // persistent instanceId (e.g. "workspace_surface_001")
  confidence: number;
  /** 'memory' = preserved from the remembered graph instead of being re-predicted */
  source: 'reactpp' | 'vlm' | 'manual' | 'memory';
  timestamp: string;
  provisional: boolean;
  /** Selective-memory status of this edge in this frame */
  memoryStatus?: 'preserved' | 'reconfirmed' | 'added';
  /** Frame index since which this relationship has been continuously valid */
  sinceFrameIndex?: number;
}

/**
 * Per-frame record written by the Selective Scene-Graph Memory: what the update
 * policy decided, where the scene changed, how much model work was skipped, and
 * the committed memory snapshot (used as "previous memory" for the next frame).
 */
export interface MemoryLedgerRecord {
  frameId: string;
  workspaceId: string;
  frameIndex: number;
  timestamp: string;
  mode: 'full' | 'selective' | 'reuse';
  reason: string;
  change: {
    cols: number;
    rows: number;
    cells: number[];
    changedRatio: number;
    rawChangedRatio: number;
    regions: [number, number, number, number][];
    timeMs: number;
  } | null;
  signature: { width: number; height: number; rgb: number[] };
  sggSkipped: boolean;
  sggMs: number;
  /** Median of the session's real forward passes, used to estimate time saved on reuse frames */
  estimatedSavedMs: number;
  /**
   * Split-model accounting (null when the single-graph model ran or the model was skipped):
   * allPairs = pairs the original model scores per photo; pairsEvaluated = pairs actually scored.
   */
  pairStats: {
    allPairs: number;
    pairsEvaluated: number;
    detMs: number;
    relMs: number;
    split: boolean;
    policy?: string;
  } | null;
  stats: import('./selectiveMemory').UpdateStats;
  snapshot: import('./selectiveMemory').MemorySnapshot;
  invalidated: { key: string; subjectId: string; predicate: string; objectId: string }[];
  suppressed: { key: string; subjectId: string; predicate: string; objectId: string }[];
  departed: { instanceId: string; label: string; status: string }[];
}

export interface EdgeTrackRecord {
  trackId: string; // `${workspaceId}::${key}`
  workspaceId: string;
  key: string;
  subjectId: string;
  predicate: string;
  objectId: string;
  intervals: { startFrameIndex: number; endFrameIndex: number | null }[];
}

export type GraphEventType =
  | 'first_seen'
  | 'moved'
  | 'relationship_added'
  | 'relationship_removed'
  | 'became_occluded'
  | 'reappeared'
  | 'uncertain_association';

export interface GraphEvent {
  eventId: string;
  workspaceId: string;
  timestamp: string;
  instanceId: string;
  eventType: GraphEventType;
  frameId: string;
  metadata?: Record<string, any>;
}

export interface VLMCandidate {
  candidateId: string;
  frameId: string;
  workspaceId: string;
  subjectId: string;
  freeTextPredicate: string;
  canonicalPredicate?: CanonicalPredicate;
  objectId: string;
  confidence: number;
  evidence: string;
  status: 'provisional' | 'confirmed' | 'rejected';
  timestamp: string;
}
