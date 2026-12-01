/**
 * Selective Scene-Graph Memory (change-aware incremental update policy).
 *
 * Problem it solves: the baseline pipeline regenerates the complete scene graph
 * for every observation and stores it as a fresh snapshot. In a fixed-camera
 * workspace most of the scene does not change between observations, yet the
 * full REACT++ forward pass is repeated and its output flickers (objects and
 * low-confidence relations appear/disappear on unchanged pixels).
 *
 * Policy (per new frame), given the previous committed memory and a ChangeMap:
 *   REUSE      no meaningful pixel change -> skip SGG entirely; carry the
 *              remembered graph forward (zero model compute).
 *   SELECTIVE  local change -> run SGG, then commit edits ONLY for objects whose
 *              region changed ("dirty"). Edges between two unchanged objects keep
 *              their remembered state (flicker suppressed); edges touching a dirty
 *              object are recomputed from the new prediction; remembered edges
 *              touching a dirty object that are no longer predicted are
 *              invalidated (their validity interval is closed).
 *   FULL       first frame or global change (camera moved / lighting) ->
 *              rebuild from the new prediction.
 *
 * Objects that the detector misses in an UNCHANGED region are HELD in memory
 * (the pixels prove nothing moved), with a confidence decay so a single false
 * positive cannot persist forever. Objects missing from a CHANGED region are
 * marked MISSING but their last-seen state is retained for retrieval.
 *
 * Every edge carries a validity interval history (EdgeTrack), so the memory can
 * answer "since when" / "until when" questions and can be stored as edits
 * instead of per-frame snapshots.
 */

import { ChangeMap, boxChangeCoverage } from './changeDetector';

export type UpdateMode = 'full' | 'selective' | 'reuse';

export type ObjectMemoryStatus = 'stable' | 'updated' | 'new' | 'held' | 'missing';
export type EdgeMemoryStatus = 'preserved' | 'reconfirmed' | 'added' | 'invalidated' | 'suppressed';

export interface MemObject {
  instanceId: string;
  label: string;
  bbox: [number, number, number, number] | null;
  confidence: number;
  status: ObjectMemoryStatus;
  /** consecutive frames this object has been held without a detection */
  heldFrames: number;
  lastDetectedFrameIndex: number;
}

export interface MemEdge {
  key: string;
  subjectId: string;
  predicate: string;
  objectId: string;
  confidence: number;
  status: EdgeMemoryStatus;
  sinceFrameIndex: number;
}

/** Committed memory state after a frame (active objects incl. held, active edges). */
export interface MemorySnapshot {
  frameIndex: number;
  imageWidth: number;
  imageHeight: number;
  objects: MemObject[];
  edges: MemEdge[];
}

export interface CurrentObject {
  instanceId: string;
  label: string;
  bbox: [number, number, number, number] | null;
  confidence: number;
}

export interface CurrentEdge {
  subjectId: string;
  predicate: string;
  objectId: string;
  confidence: number;
}

export interface UpdateStats {
  objects: Record<ObjectMemoryStatus, number>;
  edges: Record<EdgeMemoryStatus, number>;
  dirtyObjects: number;
  /** ordered object pairs among visible objects */
  totalPairs: number;
  /** ordered pairs that touch a dirty object (what a pair-level relation head would have to re-run) */
  dirtyPairs: number;
  /** edges whose state differs from the previous committed graph (added + invalidated) */
  churn: number;
}

export interface CommitResult {
  mode: UpdateMode;
  snapshot: MemorySnapshot;
  /** objects that left memory this frame (missing / expired) — kept for history */
  departed: MemObject[];
  invalidated: MemEdge[];
  suppressed: MemEdge[];
  stats: UpdateStats;
}

export interface MemoryPolicy {
  enabled: boolean;
  reuseBelow: number; // raw changed-cell ratio under which SGG is skipped
  fullAbove: number; // raw changed-cell ratio above which we rebuild
  dirtyCoverage: number; // fraction of an object's box that must change to be dirty
  holdDecay: number; // multiplicative confidence decay per held frame
  holdMinConfidence: number; // held objects below this are expired
  /**
   * Small-object trigger: a SELECTIVE update also fires when one connected region of changed cells
   * has at least this many cells, even if the global ratio is below reuseBelow (0 = disabled).
   * Catches one-off moves of small items (pen, keys) that change < 1% of the image.
   */
  minRegionCells: number;
}

export const DEFAULT_MEMORY_POLICY: MemoryPolicy = {
  enabled: true,
  reuseBelow: 0.01,
  fullAbove: 0.5,
  dirtyCoverage: 0.25,
  holdDecay: 0.85,
  holdMinConfidence: 0.15,
  minRegionCells: 0,
};

export const edgeKey = (s: string, p: string, o: string): string => `${s}__${p}__${o}`;

export function decideUpdateMode(
  change: ChangeMap | null,
  hasPrevious: boolean,
  policy: MemoryPolicy = DEFAULT_MEMORY_POLICY
): { mode: UpdateMode; reason: string } {
  if (!policy.enabled) return { mode: 'full', reason: 'Memory reuse disabled (baseline: regenerate every frame)' };
  if (!hasPrevious || !change) return { mode: 'full', reason: 'First observation: build the initial scene graph' };
  const pct = (change.rawChangedRatio * 100).toFixed(1);
  const smallObjectHit = policy.minRegionCells > 0 && (change.rawLargestRegionCells ?? 0) >= policy.minRegionCells;
  if (change.rawChangedRatio < policy.reuseBelow && smallObjectHit) {
    return { mode: 'selective', reason: `Small local change (${change.rawLargestRegionCells} connected cells, ${pct}% of image): selective update` };
  }
  if (change.rawChangedRatio < policy.reuseBelow) {
    return { mode: 'reuse', reason: `No meaningful change (${pct}% of cells): reusing remembered graph, SGG skipped` };
  }
  if (change.rawChangedRatio > policy.fullAbove) {
    return { mode: 'full', reason: `Global change (${pct}% of cells, camera/lighting): full rebuild` };
  }
  return { mode: 'selective', reason: `Local change (${pct}% of cells in ${change.regions.length} region(s)): selective update` };
}

function emptyStats(): UpdateStats {
  return {
    objects: { stable: 0, updated: 0, new: 0, held: 0, missing: 0 },
    edges: { preserved: 0, reconfirmed: 0, added: 0, invalidated: 0, suppressed: 0 },
    dirtyObjects: 0,
    totalPairs: 0,
    dirtyPairs: 0,
    churn: 0,
  };
}

/** Collapse duplicate predictions of the same triplet, keeping the max confidence; drop self-loops. */
export function dedupeEdges(edges: CurrentEdge[]): Map<string, CurrentEdge> {
  const out = new Map<string, CurrentEdge>();
  for (const e of edges) {
    if (e.subjectId === e.objectId) continue;
    const k = edgeKey(e.subjectId, e.predicate, e.objectId);
    const ex = out.get(k);
    if (!ex || e.confidence > ex.confidence) out.set(k, e);
  }
  return out;
}

/** REUSE: carry the remembered graph forward unchanged. */
export function commitReuse(prev: MemorySnapshot, frameIndex: number): CommitResult {
  const stats = emptyStats();
  const objects = prev.objects.map((o) => ({ ...o, status: 'stable' as ObjectMemoryStatus }));
  const edges = prev.edges.map((e) => ({ ...e, status: 'preserved' as EdgeMemoryStatus }));
  stats.objects.stable = objects.length;
  stats.edges.preserved = edges.length;
  const n = objects.filter((o) => o.bbox).length;
  stats.totalPairs = n * (n - 1);
  return {
    mode: 'reuse',
    snapshot: { ...prev, frameIndex, objects, edges },
    departed: [],
    invalidated: [],
    suppressed: [],
    stats,
  };
}

/** FULL: accept the new prediction as the whole truth, diffing against memory for history. */
export function commitFull(
  prev: MemorySnapshot | null,
  current: CurrentObject[],
  currentEdges: CurrentEdge[],
  frameIndex: number,
  imageWidth: number,
  imageHeight: number
): CommitResult {
  const stats = emptyStats();
  const prevObjects = new Map((prev?.objects || []).map((o) => [o.instanceId, o]));
  const prevEdges = new Map((prev?.edges || []).map((e) => [e.key, e]));
  const currIds = new Set(current.map((c) => c.instanceId));

  const objects: MemObject[] = current.map((c) => {
    const status: ObjectMemoryStatus = prevObjects.has(c.instanceId) ? 'updated' : 'new';
    stats.objects[status]++;
    return {
      instanceId: c.instanceId,
      label: c.label,
      bbox: c.bbox,
      confidence: c.confidence,
      status,
      heldFrames: 0,
      lastDetectedFrameIndex: frameIndex,
    };
  });
  stats.dirtyObjects = objects.length;

  const departed: MemObject[] = [];
  for (const [id, o] of prevObjects) {
    if (!currIds.has(id)) {
      departed.push({ ...o, status: 'missing' });
      stats.objects.missing++;
    }
  }

  const edges: MemEdge[] = [];
  const curr = dedupeEdges(currentEdges);
  for (const [k, e] of curr) {
    const old = prevEdges.get(k);
    const status: EdgeMemoryStatus = old ? 'reconfirmed' : 'added';
    stats.edges[status]++;
    edges.push({ key: k, ...e, status, sinceFrameIndex: old ? old.sinceFrameIndex : frameIndex });
  }
  const invalidated: MemEdge[] = [];
  for (const [k, e] of prevEdges) {
    if (!curr.has(k)) {
      invalidated.push({ ...e, status: 'invalidated' });
      stats.edges.invalidated++;
    }
  }
  const n = objects.filter((o) => o.bbox).length;
  stats.totalPairs = n * (n - 1);
  stats.dirtyPairs = stats.totalPairs;
  stats.churn = stats.edges.added + stats.edges.invalidated;

  return {
    mode: 'full',
    snapshot: { frameIndex, imageWidth, imageHeight, objects, edges },
    departed,
    invalidated,
    suppressed: [],
    stats,
  };
}

/**
 * Objects whose relations must be (re)computed in a SELECTIVE update: objects in a
 * changed region (now or at their remembered position) and objects not in memory yet.
 * Uses exactly the predicate commitSelective uses, so the relation head scores
 * precisely the pairs the commit will accept from the prediction.
 */
export function objectsNeedingRelations(
  prev: MemorySnapshot,
  current: CurrentObject[],
  change: ChangeMap,
  imageWidth: number,
  imageHeight: number,
  policy: MemoryPolicy = DEFAULT_MEMORY_POLICY
): Set<string> {
  const isDirtyBox = (b: [number, number, number, number] | null) =>
    !!b && boxChangeCoverage(b, imageWidth, imageHeight, change) >= policy.dirtyCoverage;
  const prevObjects = new Map(prev.objects.map((o) => [o.instanceId, o]));
  const need = new Set<string>();
  for (const c of current) {
    const old = prevObjects.get(c.instanceId);
    if (!old || isDirtyBox(c.bbox) || isDirtyBox(old.bbox)) need.add(c.instanceId);
  }
  return need;
}

/**
 * Ordered detection pairs for the relation head, as a flat [s0,o0,s1,o1,...] list of
 * box indices. With `need` = null every visible pair is returned (confidence-gated
 * full update); otherwise only pairs with at least one endpoint in `need`.
 */
export function selectRelationPairs(
  detections: { boxIndex?: number; instanceId?: string }[],
  need: Set<string> | null
): number[] {
  const dets = detections.filter((d) => d.boxIndex !== undefined);
  const out: number[] = [];
  for (const a of dets) {
    for (const b of dets) {
      if (a.boxIndex === b.boxIndex) continue;
      if (need && !(need.has(a.instanceId || '') || need.has(b.instanceId || ''))) continue;
      out.push(a.boxIndex!, b.boxIndex!);
    }
  }
  return out;
}

/** SELECTIVE: commit edits only where the scene actually changed. */
export function commitSelective(
  prev: MemorySnapshot,
  current: CurrentObject[],
  currentEdges: CurrentEdge[],
  change: ChangeMap,
  frameIndex: number,
  imageWidth: number,
  imageHeight: number,
  policy: MemoryPolicy = DEFAULT_MEMORY_POLICY
): CommitResult {
  const stats = emptyStats();
  const isDirtyBox = (b: [number, number, number, number] | null) =>
    !!b && boxChangeCoverage(b, imageWidth, imageHeight, change) >= policy.dirtyCoverage;

  const prevObjects = new Map(prev.objects.map((o) => [o.instanceId, o]));
  const currById = new Map(current.map((c) => [c.instanceId, c]));

  const objects: MemObject[] = [];
  const departed: MemObject[] = [];
  const dirty = new Set<string>();
  /** objects first seen this frame in an unchanged region (late detections) */
  const lateClean = new Set<string>();

  // 1. Objects detected now
  for (const c of current) {
    const old = prevObjects.get(c.instanceId);
    const changedHere = isDirtyBox(c.bbox) || (old ? isDirtyBox(old.bbox) : false);
    let status: ObjectMemoryStatus;
    if (!old) {
      status = 'new';
      if (changedHere) dirty.add(c.instanceId);
      else lateClean.add(c.instanceId);
    } else if (changedHere) {
      status = 'updated';
      dirty.add(c.instanceId);
    } else {
      status = 'stable';
    }
    stats.objects[status]++;
    objects.push({
      instanceId: c.instanceId,
      label: c.label,
      // Unchanged objects keep their remembered box: removes detector jitter
      bbox: status === 'stable' && old?.bbox ? old.bbox : c.bbox,
      confidence: status === 'stable' && old ? Math.max(old.confidence, c.confidence) : c.confidence,
      status,
      heldFrames: 0,
      lastDetectedFrameIndex: frameIndex,
    });
  }

  // 2. Remembered objects the detector did not return this frame
  for (const [id, o] of prevObjects) {
    if (currById.has(id)) continue;
    if (o.bbox && isDirtyBox(o.bbox)) {
      // Its region changed and it is gone: moved away, removed or occluded
      departed.push({ ...o, status: 'missing' });
      stats.objects.missing++;
      dirty.add(id);
      continue;
    }
    // Region unchanged: the detector missed it. Hold it, with decay.
    const conf = o.confidence * policy.holdDecay;
    if (conf < policy.holdMinConfidence) {
      departed.push({ ...o, status: 'missing', confidence: conf });
      stats.objects.missing++;
      dirty.add(id);
      continue;
    }
    stats.objects.held++;
    objects.push({ ...o, status: 'held', confidence: conf, heldFrames: o.heldFrames + 1 });
  }
  stats.dirtyObjects = dirty.size;

  // 3. Edges
  const prevEdges = new Map(prev.edges.map((e) => [e.key, e]));
  const curr = dedupeEdges(currentEdges);
  const alive = new Set(objects.map((o) => o.instanceId));
  const edges: MemEdge[] = [];
  const invalidated: MemEdge[] = [];
  const suppressed: MemEdge[] = [];
  const touchesDirty = (s: string, o: string) => dirty.has(s) || dirty.has(o);

  // 3a. Remembered edges
  for (const [k, e] of prevEdges) {
    const bothAlive = alive.has(e.subjectId) && alive.has(e.objectId);
    if (!bothAlive) {
      invalidated.push({ ...e, status: 'invalidated' });
      stats.edges.invalidated++;
      continue;
    }
    if (touchesDirty(e.subjectId, e.objectId)) {
      const again = curr.get(k);
      if (again) {
        edges.push({ ...e, confidence: again.confidence, status: 'reconfirmed' });
        stats.edges.reconfirmed++;
      } else {
        invalidated.push({ ...e, status: 'invalidated' });
        stats.edges.invalidated++;
      }
    } else {
      // Both endpoints unchanged: the relation cannot have changed physically
      const again = curr.get(k);
      edges.push({ ...e, confidence: again ? Math.max(e.confidence, again.confidence) : e.confidence, status: 'preserved' });
      stats.edges.preserved++;
    }
  }

  // 3b. Newly predicted edges
  for (const [k, e] of curr) {
    if (prevEdges.has(k)) continue;
    if (!alive.has(e.subjectId) || !alive.has(e.objectId)) continue;
    const involvesLate = lateClean.has(e.subjectId) || lateClean.has(e.objectId);
    if (touchesDirty(e.subjectId, e.objectId) || involvesLate) {
      edges.push({ key: k, ...e, status: 'added', sinceFrameIndex: frameIndex });
      stats.edges.added++;
    } else {
      // New relation between two unchanged, already-known objects = model flicker
      suppressed.push({ key: k, ...e, status: 'suppressed', sinceFrameIndex: frameIndex });
      stats.edges.suppressed++;
    }
  }

  const visible = objects.filter((o) => o.bbox && o.status !== 'held');
  const n = visible.length;
  stats.totalPairs = n * (n - 1);
  const nd = visible.filter((o) => dirty.has(o.instanceId)).length;
  stats.dirtyPairs = n * (n - 1) - (n - nd) * (n - nd - 1);
  stats.churn = stats.edges.added + stats.edges.invalidated;

  return {
    mode: 'selective',
    snapshot: { frameIndex, imageWidth, imageHeight, objects, edges },
    departed,
    invalidated,
    suppressed,
    stats,
  };
}

/* ------------------------------------------------------------------ */
/* Edge validity intervals                                             */
/* ------------------------------------------------------------------ */

export interface EdgeInterval {
  startFrameIndex: number;
  endFrameIndex: number | null; // null = still valid
}

export interface EdgeTrack {
  key: string;
  subjectId: string;
  predicate: string;
  objectId: string;
  intervals: EdgeInterval[];
}

/**
 * Applies a commit to the edge-interval history. Active edges open/extend an
 * interval; invalidated edges close their open interval at the previous frame.
 */
export function applyCommitToTracks(tracks: Map<string, EdgeTrack>, commit: CommitResult, frameIndex: number): Map<string, EdgeTrack> {
  const touched = new Set<string>();
  for (const e of commit.snapshot.edges) {
    touched.add(e.key);
    let t = tracks.get(e.key);
    if (!t) {
      t = { key: e.key, subjectId: e.subjectId, predicate: e.predicate, objectId: e.objectId, intervals: [] };
      tracks.set(e.key, t);
    }
    const last = t.intervals[t.intervals.length - 1];
    if (!last || last.endFrameIndex !== null) t.intervals.push({ startFrameIndex: frameIndex, endFrameIndex: null });
  }
  for (const e of commit.invalidated) {
    const t = tracks.get(e.key);
    if (!t || touched.has(e.key)) continue;
    const last = t.intervals[t.intervals.length - 1];
    if (last && last.endFrameIndex === null) last.endFrameIndex = Math.max(last.startFrameIndex, frameIndex - 1);
  }
  return tracks;
}
