/**
 * Tests for the Selective Scene-Graph Memory: change detector, update policy,
 * selective commit semantics, and edge validity intervals.
 */

import assert from 'assert';
import { signatureFromRGBA, diffSignatures, boxChangeCoverage } from '../../src/memory/changeDetector';
import {
  decideUpdateMode,
  commitFull,
  commitReuse,
  commitSelective,
  applyCommitToTracks,
  objectsNeedingRelations,
  selectRelationPairs,
  DEFAULT_MEMORY_POLICY,
  EdgeTrack,
  CurrentObject,
  CurrentEdge,
} from '../../src/memory/selectiveMemory';

const W = 640;
const H = 480;

/** Synthetic desk: textured background plus coloured rectangles ("objects"). */
function makeImage(rects: { x: number; y: number; w: number; h: number; rgb: [number, number, number] }[], opts: { gain?: number; noise?: number; seed?: number } = {}): Uint8Array {
  const { gain = 1, noise = 0, seed = 1 } = opts;
  let s = seed >>> 0;
  const rand = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
  const data = new Uint8Array(W * H * 4);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 4;
      let r = 150 + ((x >> 4) % 2) * 20;
      let g = 120 + ((y >> 4) % 2) * 15;
      let b = 90;
      for (const rc of rects) {
        if (x >= rc.x && x < rc.x + rc.w && y >= rc.y && y < rc.y + rc.h) [r, g, b] = rc.rgb;
      }
      const n = noise ? (rand() * 2 - 1) * noise : 0;
      data[i] = Math.max(0, Math.min(255, r * gain + n));
      data[i + 1] = Math.max(0, Math.min(255, g * gain + n));
      data[i + 2] = Math.max(0, Math.min(255, b * gain + n));
      data[i + 3] = 255;
    }
  }
  return data;
}

const laptop = { x: 300, y: 120, w: 220, h: 140, rgb: [60, 60, 70] as [number, number, number] };
const book = { x: 80, y: 300, w: 160, h: 100, rgb: [220, 200, 210] as [number, number, number] };
const mugOnBook = { x: 120, y: 250, w: 60, h: 60, rgb: [150, 80, 40] as [number, number, number] };
const mugByLaptop = { x: 540, y: 300, w: 60, h: 60, rgb: [150, 80, 40] as [number, number, number] };

export function testSelectiveMemory() {
  console.log('--- Testing Selective Scene-Graph Memory ---');

  // ---------------- Change detector ----------------
  const sig = (d: Uint8Array) => signatureFromRGBA(d, W, H);
  const base = makeImage([laptop, book, mugOnBook]);

  const same = diffSignatures(sig(base), sig(base));
  assert.strictEqual(same.rawChangedRatio, 0, 'identical frames must show no change');

  const noisy = diffSignatures(sig(base), sig(makeImage([laptop, book, mugOnBook], { noise: 8, seed: 7 })));
  assert.strictEqual(noisy.rawChangedRatio, 0, 'sensor noise must not register as change');

  const brighter = diffSignatures(sig(base), sig(makeImage([laptop, book, mugOnBook], { gain: 1.15 })));
  assert.ok(brighter.rawChangedRatio < DEFAULT_MEMORY_POLICY.reuseBelow, 'global exposure drift must be compensated');

  const moved = diffSignatures(sig(base), sig(makeImage([laptop, book, mugByLaptop])));
  assert.ok(moved.rawChangedRatio > 0.01 && moved.rawChangedRatio < 0.2, `local move should be a local change (got ${moved.rawChangedRatio})`);
  assert.ok(moved.regions.length >= 1, 'moved object should produce change regions');
  const covMugOld = boxChangeCoverage([120, 250, 180, 310], W, H, moved);
  const covLaptop = boxChangeCoverage([300, 120, 520, 260], W, H, moved);
  assert.ok(covMugOld > 0.5, 'old mug location must be marked changed');
  assert.ok(covLaptop < DEFAULT_MEMORY_POLICY.dirtyCoverage, 'unmoved laptop must stay clean');

  // Same scene at half resolution compares cleanly (signatures are resolution-independent) ...
  const half = new Uint8Array(320 * 240 * 4);
  for (let y = 0; y < 240; y++)
    for (let x = 0; x < 320; x++)
      for (let c = 0; c < 4; c++) half[(y * 320 + x) * 4 + c] = base[(y * 2 * W + x * 2) * 4 + c];
  assert.ok(diffSignatures(sig(base), signatureFromRGBA(half, 320, 240)).rawChangedRatio < 0.02, 'same view at lower resolution is not a change');
  // ... but a different aspect ratio (different camera framing) is a full change
  const square = diffSignatures(sig(base), signatureFromRGBA(makeImage([]).slice(0, 320 * 320 * 4), 320, 320));
  assert.strictEqual(square.changedRatio, 1, 'different framing = full change');
  console.log('✓ Change detector: zero change on identical/noisy/exposure-shifted frames, localises a moved object');

  // ---------------- Update policy ----------------
  assert.strictEqual(decideUpdateMode(null, false).mode, 'full');
  assert.strictEqual(decideUpdateMode(same, true).mode, 'reuse');
  assert.strictEqual(decideUpdateMode(moved, true).mode, 'selective');
  assert.strictEqual(decideUpdateMode({ ...moved, rawChangedRatio: 0.8 }, true).mode, 'full');
  assert.strictEqual(decideUpdateMode(same, true, { ...DEFAULT_MEMORY_POLICY, enabled: false }).mode, 'full');
  console.log('✓ Update policy: full on first frame, reuse when static, selective on local change, full on global change or when disabled');

  // Drift: a mug creeping 3 px per frame. Each frame-to-frame change is tiny, but comparing against the
  // last frame the model actually ran on (the reference) must accumulate it and trigger an update.
  let reference = sig(makeImage([laptop, book, { ...mugOnBook, x: 120 }]));
  let prevFrame = reference;
  let triggeredAt = -1;
  let maxStep = 0;
  for (let k = 1; k <= 30 && triggeredAt < 0; k++) {
    const cur = sig(makeImage([laptop, book, { ...mugOnBook, x: 120 + 3 * k }]));
    maxStep = Math.max(maxStep, diffSignatures(prevFrame, cur).rawChangedRatio);
    const m = decideUpdateMode(diffSignatures(reference, cur), true).mode;
    if (m !== 'reuse') triggeredAt = k;
    else prevFrame = cur; // reference stays put on reuse frames
  }
  assert.ok(maxStep < DEFAULT_MEMORY_POLICY.reuseBelow, `each step alone is below the reuse threshold (max ${maxStep})`);
  assert.ok(triggeredAt > 0, 'slow drift must eventually trigger an update when compared to the reference frame');
  console.log(`✓ Drift: 3 px/frame motion (each step < 1% change) triggers an update after ${triggeredAt} frames`);

  // Small one-off move (a pen-sized object): below 1% globally, so the default policy reuses;
  // the optional small-object trigger catches it, while sensor noise still never triggers.
  const pen = { x: 100, y: 120, w: 40, h: 10, rgb: [40, 40, 200] as [number, number, number] };
  const penBefore = sig(makeImage([laptop, book, mugOnBook, pen]));
  const penAfter = sig(makeImage([laptop, book, mugOnBook, { ...pen, x: 160 }]));
  const penMove = diffSignatures(penBefore, penAfter);
  assert.ok(penMove.rawChangedRatio < DEFAULT_MEMORY_POLICY.reuseBelow, `pen move is below the global threshold (${penMove.rawChangedRatio})`);
  assert.strictEqual(decideUpdateMode(penMove, true).mode, 'reuse', 'default policy misses the small move (documented limitation)');
  const withTrigger = { ...DEFAULT_MEMORY_POLICY, minRegionCells: 2 };
  assert.strictEqual(decideUpdateMode(penMove, true, withTrigger).mode, 'selective', 'small-object trigger catches it');
  assert.strictEqual(decideUpdateMode(noisy, true, withTrigger).mode, 'reuse', 'noise does not fire the small-object trigger');
  console.log(`✓ Small-object trigger: a pen move (${(penMove.rawChangedRatio * 100).toFixed(2)}% of cells, region of ${penMove.rawLargestRegionCells}) is caught; noise is not`);

  // ---------------- Commit semantics ----------------
  const f1Objects: CurrentObject[] = [
    { instanceId: 'laptop_001', label: 'laptop', bbox: [300, 120, 520, 260], confidence: 0.95 },
    { instanceId: 'book_001', label: 'book', bbox: [80, 300, 240, 400], confidence: 0.7 },
    { instanceId: 'cup_001', label: 'cup', bbox: [120, 250, 180, 310], confidence: 0.85 },
    { instanceId: 'vase_001', label: 'vase', bbox: [20, 40, 70, 110], confidence: 0.6 },
  ];
  const f1Edges: CurrentEdge[] = [
    { subjectId: 'cup_001', predicate: 'on', objectId: 'book_001', confidence: 0.6 },
    { subjectId: 'laptop_001', predicate: 'next_to', objectId: 'book_001', confidence: 0.4 },
    { subjectId: 'vase_001', predicate: 'next_to', objectId: 'laptop_001', confidence: 0.35 },
    { subjectId: 'cup_001', predicate: 'on', objectId: 'book_001', confidence: 0.3 }, // duplicate prediction
  ];
  const c1 = commitFull(null, f1Objects, f1Edges, 1, W, H);
  assert.strictEqual(c1.snapshot.edges.length, 3, 'duplicate triplets must be collapsed');
  assert.strictEqual(c1.stats.objects.new, 4);

  // Frame 2: mug moved next to the laptop; model also hallucinates a new edge between two unchanged objects
  const f2Objects: CurrentObject[] = [
    { instanceId: 'laptop_001', label: 'laptop', bbox: [302, 121, 521, 259], confidence: 0.94 },
    { instanceId: 'book_001', label: 'book', bbox: [81, 301, 239, 399], confidence: 0.66 },
    { instanceId: 'cup_001', label: 'cup', bbox: [540, 300, 600, 360], confidence: 0.84 },
    { instanceId: 'vase_001', label: 'vase', bbox: [21, 41, 70, 109], confidence: 0.58 },
  ];
  const f2Edges: CurrentEdge[] = [
    { subjectId: 'cup_001', predicate: 'next_to', objectId: 'laptop_001', confidence: 0.5 },
    { subjectId: 'vase_001', predicate: 'in_front_of', objectId: 'laptop_001', confidence: 0.12 },
  ];
  const c2 = commitSelective(c1.snapshot, f2Objects, f2Edges, moved, 2, W, H);
  const st = (id: string) => c2.snapshot.objects.find((o) => o.instanceId === id)?.status;
  assert.strictEqual(st('cup_001'), 'updated', 'moved mug must be updated');
  assert.strictEqual(st('laptop_001'), 'stable', 'laptop untouched');
  assert.deepStrictEqual(c2.snapshot.objects.find((o) => o.instanceId === 'laptop_001')!.bbox, [300, 120, 520, 260], 'stable object keeps remembered box (no jitter)');
  const keys = new Set(c2.snapshot.edges.map((e) => e.key));
  assert.ok(keys.has('cup_001__next_to__laptop_001'), 'new relation of moved object must be added');
  assert.ok(keys.has('vase_001__next_to__laptop_001'), 'relation between unchanged objects must be preserved even though the model dropped it');
  assert.strictEqual(st('book_001'), 'updated', 'book under the moved mug changed visually, so its relations are re-checked (conservative)');
  assert.ok(!keys.has('cup_001__on__book_001'), 'stale relation of moved object must be removed');
  assert.ok(c2.invalidated.some((e) => e.key === 'cup_001__on__book_001'));
  assert.ok(c2.suppressed.some((e) => e.key === 'vase_001__in_front_of__laptop_001'), 'flicker edge between unchanged objects must be suppressed');
  assert.ok(c2.stats.dirtyPairs < c2.stats.totalPairs, 'only pairs touching changed objects need inference');
  console.log('✓ Selective commit: updates moved object, preserves unchanged relations, invalidates stale ones, suppresses flicker');

  // Frame 3: static scene but the detector misses the vase -> held, with decay
  const f3Objects = f2Objects.filter((o) => o.instanceId !== 'vase_001');
  const c3 = commitSelective(c2.snapshot, f3Objects, [], same, 3, W, H);
  const heldBook = c3.snapshot.objects.find((o) => o.instanceId === 'vase_001');
  assert.strictEqual(heldBook?.status, 'held', 'missed object in unchanged region must be held');
  assert.ok(heldBook!.confidence < 0.6, 'held confidence must decay');
  assert.ok(c3.snapshot.edges.some((e) => e.key === 'vase_001__next_to__laptop_001'), 'relations of held object survive');

  // Repeated misses eventually expire a held object (protects against frozen false positives)
  let snap = c3.snapshot;
  let expired = false;
  for (let k = 4; k < 30 && !expired; k++) {
    const c = commitSelective(snap, f3Objects, [], same, k, W, H);
    expired = c.departed.some((o) => o.instanceId === 'vase_001');
    snap = c.snapshot;
  }
  assert.ok(expired, 'held object must expire after repeated misses');

  // Object vanishing from a CHANGED region -> missing, relations invalidated
  const gone = diffSignatures(sig(makeImage([laptop, book, mugByLaptop])), sig(makeImage([laptop, book])));
  const c4 = commitSelective(c2.snapshot, f2Objects.filter((o) => o.instanceId !== 'cup_001'), [], gone, 4, W, H);
  assert.ok(c4.departed.some((o) => o.instanceId === 'cup_001' && o.status === 'missing'), 'object leaving a changed area is missing');
  assert.ok(c4.invalidated.some((e) => e.key === 'cup_001__next_to__laptop_001'), 'its relations are closed');
  console.log('✓ Memory hold: detector misses held with decay and expiry; objects leaving changed areas marked missing');

  // Reuse
  const r = commitReuse(c2.snapshot, 5);
  assert.strictEqual(r.snapshot.edges.length, c2.snapshot.edges.length);
  assert.strictEqual(r.stats.edges.preserved, c2.snapshot.edges.length);
  assert.strictEqual(r.stats.dirtyPairs, 0, 'reuse needs no relation inference');
  console.log('✓ Reuse: remembered graph carried forward with zero inference');

  // ---------------- Edge validity intervals ----------------
  const tracks = new Map<string, EdgeTrack>();
  applyCommitToTracks(tracks, c1, 1);
  applyCommitToTracks(tracks, c2, 2);
  const onBook = tracks.get('cup_001__on__book_001')!;
  assert.deepStrictEqual(onBook.intervals, [{ startFrameIndex: 1, endFrameIndex: 1 }], 'closed when invalidated');
  const byLaptop = tracks.get('cup_001__next_to__laptop_001')!;
  assert.deepStrictEqual(byLaptop.intervals, [{ startFrameIndex: 2, endFrameIndex: null }], 'opened when added');
  applyCommitToTracks(tracks, r, 3);
  assert.strictEqual(tracks.get('vase_001__next_to__laptop_001')!.intervals.length, 1, 'continuous relation keeps one interval');
  console.log('✓ Edge tracks: intervals open, extend and close with the scene');

  // ---------------- Pair selection for the split relation head ----------------
  const need = objectsNeedingRelations(c1.snapshot, f2Objects, moved, W, H);
  // must agree with the commit: exactly the objects the commit treats as changed/new
  const committedChanged = new Set(c2.snapshot.objects.filter((o) => o.status === 'updated' || o.status === 'new').map((o) => o.instanceId));
  assert.deepStrictEqual([...need].sort(), [...committedChanged].sort(), 'pair selection and commit must agree on changed objects');
  const dets = f2Objects.map((o, i) => ({ boxIndex: i, instanceId: o.instanceId }));
  const allPairs = selectRelationPairs(dets, null);
  assert.strictEqual(allPairs.length / 2, 4 * 3, 'confidence-gated full update scores every ordered pair once');
  const sel = selectRelationPairs(dets, need);
  for (let i = 0; i < sel.length; i += 2) {
    const a = dets[sel[i]].instanceId;
    const b = dets[sel[i + 1]].instanceId;
    assert.ok(need.has(a) || need.has(b), 'every selected pair touches a changed object');
  }
  const untouched = allPairs.length / 2 - sel.length / 2;
  assert.strictEqual(untouched, (4 - need.size) * (4 - need.size - 1), 'only pairs between two unchanged objects are skipped');
  assert.deepStrictEqual(selectRelationPairs(dets, new Set()), [], 'nothing changed -> relation head not run');
  console.log('✓ Pair selection: scores exactly the pairs touching changed objects, consistent with the commit');

  console.log('Selective Scene-Graph Memory tests passed.\n');
}
