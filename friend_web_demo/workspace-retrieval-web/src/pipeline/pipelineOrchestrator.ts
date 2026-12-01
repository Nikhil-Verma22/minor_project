/**
 * Pipeline Orchestrator.
 * Central manager enforcing the strict execution sequence:
 * Upload RGB image -> REACT++ SGG -> Identity Association -> 2D Scene Graph -> Workspace Memory -> NLQ -> Graph/Memory Reasoning -> (only if unresolved) SmolVLM Fallback -> Validated Answer.
 */

import { PipelineStage, PipelineCallbacks } from './pipelineTypes';
import { SGGEngine, SGGInferenceResult, ModelStatus } from '../models/sgg/SGGEngine';
import { ReactPlusPlusOnnxWebEngine } from '../models/sgg/ReactPlusPlusOnnxWebEngine';
import { VLMEngine } from '../models/vlm/VLMEngine';
import { SmolVLMExecuTorchEngine } from '../models/vlm/SmolVLMExecuTorchEngine';
import { IdentityAssociation } from '../memory/identityAssociation';
import { GraphBuilder } from '../graph/graphBuilder';
import { SceneGraph } from '../graph/graphTypes';
import { MemoryRepository } from '../memory/memoryRepository';
import { QueryParser } from '../nlq/parser';
import { QueryExecutor } from '../nlq/queryExecutor';
import { NLQResult, ConversationContext, QueryScope } from '../nlq/queryTypes';
import { generateId, formatFrameId } from '../utils/ids';
import { extractVisualDescriptor } from '../utils/visualDescriptor';
import { getCurrentIsoTimestamp } from '../utils/time';
import { logMessage } from '../utils/logging';
import { imageSourceToDataUrl } from '../utils/image';
import {
  WorkspaceRecord,
  SequenceRecord,
  FrameRecord,
  RelationshipFact,
  VLMCandidate,
  ObjectObservation,
  PersistentObjectInstance,
  GraphEvent,
  MemoryLedgerRecord,
  EdgeTrackRecord,
} from '../memory/memoryTypes';
import { SGGObjectDetection, SGGRelation } from '../models/sgg/SGGEngine';
import { CanonicalPredicate } from '../config/predicates';
import { WORKSPACE_SURFACE_ENTITY } from '../config/workspaceDomains';
import {
  signatureFromImageSource,
  diffSignatures,
  serializeSignature,
  deserializeSignature,
} from '../memory/changeDetector';
import {
  DEFAULT_MEMORY_POLICY,
  MemoryPolicy,
  CommitResult,
  CurrentObject,
  CurrentEdge,
  MemObject,
  EdgeTrack,
  decideUpdateMode,
  commitFull,
  commitReuse,
  commitSelective,
  applyCommitToTracks,
  objectsNeedingRelations,
  selectRelationPairs,
} from '../memory/selectiveMemory';

export class PipelineOrchestrator {
  private sggEngine: SGGEngine;
  private vlmEngine: VLMEngine | null = null;
  private parser = new QueryParser();

  private currentStage: PipelineStage = 'idle';
  private callbacks: PipelineCallbacks = {};

  private currentWorkspaceId = 'ws_default';
  private currentDomainId = 'student_workspace';
  private currentSequenceId = 'seq_001';
  private frameCount = 0;

  private currentImageBitmap: ImageBitmap | null = null;
  private currentImageSource: CanvasImageSource | null = null;
  private currentImageBlob: Blob | null = null;
  private currentGraph: SceneGraph | null = null;
  private latestSggResult: SGGInferenceResult | null = null;
  private memoryPolicy: MemoryPolicy = { ...DEFAULT_MEMORY_POLICY };
  private sggMsHistory: number[] = [];

  constructor(callbacks?: PipelineCallbacks) {
    this.sggEngine = new ReactPlusPlusOnnxWebEngine('yolo12n');
    if (callbacks) this.callbacks = callbacks;
  }

  setCallbacks(callbacks: PipelineCallbacks): void {
    this.callbacks = { ...this.callbacks, ...callbacks };
  }

  getStage(): PipelineStage {
    return this.currentStage;
  }

  getCurrentGraph(): SceneGraph | null {
    return this.currentGraph;
  }

  getLatestSggResult(): SGGInferenceResult | null {
    return this.latestSggResult;
  }

  private setStage(stage: PipelineStage, msg?: string): void {
    this.currentStage = stage;
    this.callbacks.onStageChange?.(stage, msg);
    logMessage('info', 'PipelineOrchestrator', `Stage changed to: ${stage} (${msg || ''})`);
  }

  async initialize(workspaceId = 'ws_default', domainId = 'student_workspace'): Promise<ModelStatus> {
    this.currentWorkspaceId = workspaceId;
    this.currentDomainId = domainId;
    const existingFrames = await MemoryRepository.getFrames(workspaceId);
    this.frameCount = existingFrames.length;
    this.setStage('idle', 'Initializing REACT++...');
    const status = await this.sggEngine.initialize();
    return status;
  }

  setWorkspace(workspaceId: string, domainId: string): void {
    this.currentWorkspaceId = workspaceId;
    this.currentDomainId = domainId;
    this.frameCount = 0;
    this.currentSequenceId = generateId('seq');
  }

  /** Enable/disable the Selective Scene-Graph Memory (disabled = baseline: full SGG every frame). */
  setMemoryPolicy(policy: Partial<MemoryPolicy>): void {
    this.memoryPolicy = { ...this.memoryPolicy, ...policy };
  }

  getMemoryPolicy(): MemoryPolicy {
    return { ...this.memoryPolicy };
  }

  /** Median duration of real forward passes in this session (used to estimate time saved by reuse). */
  private typicalSggMs(): number {
    if (this.sggMsHistory.length === 0) return 0;
    const s = [...this.sggMsHistory].sort((a, b) => a - b);
    return s[Math.floor(s.length / 2)];
  }

  /**
   * Process an uploaded RGB workspace image through Change Detection, (selective) SGG,
   * Identity, Graph, and Memory.
   */
  async processImage(
    imageSource: ImageBitmap | HTMLImageElement | HTMLCanvasElement,
    imageBlob?: Blob,
    filename = 'workspace_upload.jpg'
  ): Promise<{ sggResult: SGGInferenceResult; graph: SceneGraph; ledger: MemoryLedgerRecord }> {
    try {
      this.currentImageBlob = imageBlob || null;
      this.currentImageSource = imageSource;
      if (imageSource instanceof ImageBitmap) {
        this.currentImageBitmap = imageSource;
      }

      this.setStage('image_loaded', 'Image loaded');

      // 0. Change detection against the remembered scene (a few ms on a 160px signature)
      this.setStage('change_detection', 'Comparing with the remembered scene...');
      const signature = signatureFromImageSource(imageSource as any);
      const prevLedger = await MemoryRepository.getLatestLedger(this.currentWorkspaceId);
      const prevSignature = prevLedger?.signature ? deserializeSignature(prevLedger.signature) : null;
      const change = prevSignature ? diffSignatures(prevSignature, signature) : null;
      const decision = decideUpdateMode(change, Boolean(prevLedger?.snapshot), this.memoryPolicy);

      const timestamp = getCurrentIsoTimestamp();
      this.frameCount += 1;
      const frameIndex = this.frameCount;
      const frameId = formatFrameId(this.currentSequenceId, frameIndex);
      const existingInstances = await MemoryRepository.getInstances(this.currentWorkspaceId);
      const instanceById = new Map(existingInstances.map((i) => [i.instanceId, i]));

      let sggResult: SGGInferenceResult;
      let commit: CommitResult;
      let observations: ObjectObservation[] = [];
      let newInstances: PersistentObjectInstance[] = [];
      let updatedInstances: PersistentObjectInstance[] = [];
      let events: GraphEvent[] = [];
      let sggMs = 0;
      let pairStats: MemoryLedgerRecord['pairStats'] = null;

      if (decision.mode === 'reuse' && prevLedger) {
        // ---------------- REUSE: skip the model entirely ----------------
        this.setStage('memory_reuse', decision.reason);
        commit = commitReuse(prevLedger.snapshot, frameIndex);
        for (const o of commit.snapshot.objects) {
          const inst = instanceById.get(o.instanceId);
          if (o.bbox) {
            observations.push(this.memoryObservation(o, inst, frameId, timestamp, 'memory_reuse'));
          }
          if (inst && o.status !== 'held') {
            updatedInstances.push({ ...inst, lastSeenTimestamp: timestamp, lastSeenFrameId: frameId, status: 'active' });
          }
        }
        sggResult = this.resultFromSnapshot(commit, frameId, new Map());
      } else {
        // ---------------- FULL / SELECTIVE: run REACT++ ----------------
        // Split engine: detector now, relation head later on only the pairs that need it.
        const splitEngine =
          this.sggEngine.supportsPairSelection?.() && this.sggEngine.detect && this.sggEngine.relate ? this.sggEngine : null;
        let detectionHandle: string | null = null;
        let allPairsInModel = 0;
        if (splitEngine) {
          this.setStage('sgg_running', 'Running REACT++ detector...');
          const det = await splitEngine.detect!(imageSource);
          detectionHandle = det.detectionHandle;
          allPairsInModel = det.allPairs;
          sggResult = {
            frameId,
            modelId: 'react_pp',
            modelVariant: 'yolo12n',
            executionProvider: 'webgpu',
            imageWidth: det.imageWidth,
            imageHeight: det.imageHeight,
            objects: det.objects,
            relationships: [],
            timings: { preprocessMs: det.preprocessMs, inferenceMs: det.detMs, postprocessMs: 0, totalMs: det.preprocessMs + det.detMs },
          };
          pairStats = { allPairs: det.allPairs, pairsEvaluated: 0, detMs: det.detMs, relMs: 0, split: true };
        } else {
          this.setStage('sgg_running', 'Running REACT++ YOLOv12n forward pass...');
          sggResult = await this.sggEngine.infer(imageSource);
        }

        for (const obj of sggResult.objects) {
          obj.visualDescriptor = extractVisualDescriptor(imageSource, obj.bbox, sggResult.imageWidth, sggResult.imageHeight);
        }

        this.setStage('identity_association', 'Associating object identities against workspace memory...');
        const latestObsMap = new Map();
        for (const inst of existingInstances) {
          const obsHistory = await MemoryRepository.getObservationsForInstance(inst.instanceId);
          if (obsHistory.length > 0) latestObsMap.set(inst.instanceId, obsHistory[obsHistory.length - 1]);
        }
        const association = IdentityAssociation.associateDetections(
          sggResult.objects,
          existingInstances,
          latestObsMap,
          this.currentWorkspaceId,
          frameId,
          timestamp,
          sggResult.imageWidth,
          sggResult.imageHeight
        );
        for (const obj of sggResult.objects) {
          const inst = association.instanceMap.get(obj.detectionId);
          if (inst) obj.instanceId = inst.instanceId;
        }

        // Instance-level view of the prediction
        const detectionOfInstance = new Map<string, string>();
        const current: CurrentObject[] = [];
        for (const o of sggResult.objects) {
          const inst = association.instanceMap.get(o.detectionId);
          if (!inst || detectionOfInstance.has(inst.instanceId)) continue;
          detectionOfInstance.set(inst.instanceId, o.detectionId);
          const isSurface = inst.instanceId === WORKSPACE_SURFACE_ENTITY.instanceId;
          current.push({ instanceId: inst.instanceId, label: o.projectCategory || o.modelLabel, bbox: isSurface ? null : o.bbox, confidence: o.confidence });
        }
        // Relation head on the selected pairs only (split engine)
        if (splitEngine && detectionHandle) {
          let pairs: number[] | 'all';
          let pairPolicy: string;
          if (!this.memoryPolicy.enabled) {
            pairs = 'all'; // baseline: every proposal pair, identical to the single-graph model
            pairPolicy = 'all proposal pairs (baseline)';
          } else if (decision.mode === 'selective' && prevLedger && change) {
            const need = objectsNeedingRelations(prevLedger.snapshot, current, change, sggResult.imageWidth, sggResult.imageHeight, this.memoryPolicy);
            pairs = selectRelationPairs(sggResult.objects, need);
            pairPolicy = `pairs touching ${need.size} changed/new object(s)`;
          } else {
            pairs = selectRelationPairs(sggResult.objects, null);
            pairPolicy = 'pairs among confident detections';
          }
          this.setStage('sgg_running', `Running REACT++ relation head on ${pairs === 'all' ? allPairsInModel : pairs.length / 2} pairs...`);
          const relStage = await splitEngine.relate!(detectionHandle, pairs);
          sggResult.relationships = relStage.relationships;
          sggResult.timings.inferenceMs += relStage.relMs;
          sggResult.timings.totalMs += relStage.relMs;
          pairStats = { allPairs: allPairsInModel, pairsEvaluated: relStage.pairsEvaluated, detMs: pairStats!.detMs, relMs: relStage.relMs, split: true, policy: pairPolicy };
        }
        sggMs = sggResult.timings.totalMs;
        this.sggMsHistory.push(sggMs);

        const currentEdges: CurrentEdge[] = [];
        for (const rel of sggResult.relationships) {
          const s = association.instanceMap.get(rel.subjectDetectionId);
          const ob = association.instanceMap.get(rel.objectDetectionId);
          if (s && ob && rel.canonicalPredicate) {
            currentEdges.push({ subjectId: s.instanceId, predicate: rel.canonicalPredicate, objectId: ob.instanceId, confidence: rel.confidence });
          }
        }

        commit =
          decision.mode === 'selective' && prevLedger && change
            ? commitSelective(prevLedger.snapshot, current, currentEdges, change, frameIndex, sggResult.imageWidth, sggResult.imageHeight, this.memoryPolicy)
            : commitFull(prevLedger?.snapshot || null, current, currentEdges, frameIndex, sggResult.imageWidth, sggResult.imageHeight);

        observations = [...association.observations];
        newInstances = association.newInstances;
        updatedInstances = [...association.updatedInstances];
        events = [...association.events];
        for (const inst of [...existingInstances, ...newInstances]) instanceById.set(inst.instanceId, inst);

        // Held objects: not re-detected, but their region is unchanged -> keep them in this frame
        for (const o of commit.snapshot.objects) {
          if (o.status === 'held' && o.bbox) {
            observations.push(this.memoryObservation(o, instanceById.get(o.instanceId), frameId, timestamp, 'memory_hold'));
          }
        }
        // Objects whose region changed and that vanished: missing, last-seen state retained
        for (const o of commit.departed) {
          const inst = instanceById.get(o.instanceId);
          if (inst) updatedInstances.push({ ...inst, status: 'missing' });
          events.push({ eventId: generateId('evt'), workspaceId: this.currentWorkspaceId, timestamp, instanceId: o.instanceId, eventType: 'became_occluded', frameId, metadata: { reason: 'missing_from_changed_region', lastBbox: o.bbox } });
        }
        for (const e of commit.invalidated) {
          events.push({ eventId: generateId('evt'), workspaceId: this.currentWorkspaceId, timestamp, instanceId: e.subjectId, eventType: 'relationship_removed', frameId, metadata: { predicate: e.predicate, objectId: e.objectId, validSinceFrameIndex: e.sinceFrameIndex } });
        }
        for (const e of commit.snapshot.edges.filter((x) => x.status === 'added' && x.confidence >= 0.2)) {
          events.push({ eventId: generateId('evt'), workspaceId: this.currentWorkspaceId, timestamp, instanceId: e.subjectId, eventType: 'relationship_added', frameId, metadata: { predicate: e.predicate, objectId: e.objectId } });
        }

        sggResult = this.resultFromSnapshot(commit, frameId, detectionOfInstance, sggResult);
      }

      this.latestSggResult = sggResult;
      this.callbacks.onSggResult?.(sggResult);
      this.setStage('sgg_completed', `${decision.mode.toUpperCase()}: ${sggResult.objects.length} objects, ${sggResult.relationships.length} relations`);

      // Relationship facts = the committed (memory-consistent) edges
      const relationshipFacts: RelationshipFact[] = commit.snapshot.edges.map((e) => ({
        relationshipId: generateId('rel'),
        frameId,
        workspaceId: this.currentWorkspaceId,
        subjectId: e.subjectId,
        predicate: e.predicate as CanonicalPredicate,
        objectId: e.objectId,
        confidence: e.confidence,
        source: e.status === 'preserved' ? 'memory' : 'reactpp',
        timestamp,
        provisional: e.confidence < 0.2,
        memoryStatus: e.status === 'preserved' || e.status === 'reconfirmed' || e.status === 'added' ? e.status : undefined,
        sinceFrameIndex: e.sinceFrameIndex,
      }));

      // 4. Graph Building
      this.setStage('graph_building', 'Constructing 2D Scene Graph...');
      const instancesMap = new Map<string, any>(instanceById);
      for (const inst of newInstances) instancesMap.set(inst.instanceId, inst);

      const graph = GraphBuilder.buildGraph(
        frameId,
        timestamp,
        observations,
        relationshipFacts,
        instancesMap
      );

      // Edge validity intervals
      const trackMap = new Map<string, EdgeTrack>();
      for (const t of await MemoryRepository.getEdgeTracks(this.currentWorkspaceId)) {
        trackMap.set(t.key, { key: t.key, subjectId: t.subjectId, predicate: t.predicate, objectId: t.objectId, intervals: t.intervals });
      }
      applyCommitToTracks(trackMap, commit, frameIndex);
      const touchedKeys = new Set([...commit.snapshot.edges.map((e) => e.key), ...commit.invalidated.map((e) => e.key)]);
      const edgeTracks: EdgeTrackRecord[] = [...trackMap.values()]
        .filter((t) => touchedKeys.has(t.key))
        .map((t) => ({ ...t, trackId: `${this.currentWorkspaceId}::${t.key}`, workspaceId: this.currentWorkspaceId }));

      const ledger: MemoryLedgerRecord = {
        frameId,
        workspaceId: this.currentWorkspaceId,
        frameIndex,
        timestamp,
        mode: decision.mode,
        reason: decision.reason,
        change: change
          ? { cols: change.cols, rows: change.rows, cells: change.cells, changedRatio: change.changedRatio, rawChangedRatio: change.rawChangedRatio, regions: change.regions, timeMs: change.timeMs }
          : null,
        // Drift-safe reference: a reused frame keeps the reference signature of the last frame the
        // model actually saw, so slow changes accumulate until they cross the threshold.
        signature: decision.mode === 'reuse' && prevLedger?.signature ? prevLedger.signature : serializeSignature(signature),
        sggSkipped: decision.mode === 'reuse',
        sggMs,
        estimatedSavedMs: decision.mode === 'reuse' ? this.typicalSggMs() : 0,
        pairStats,
        stats: commit.stats,
        snapshot: commit.snapshot,
        invalidated: commit.invalidated.map(({ key, subjectId, predicate, objectId }) => ({ key, subjectId, predicate, objectId })),
        suppressed: commit.suppressed.map(({ key, subjectId, predicate, objectId }) => ({ key, subjectId, predicate, objectId })),
        departed: commit.departed.map((o) => ({ instanceId: o.instanceId, label: o.label, status: o.status })),
      };
      this.currentGraph = graph;
      this.callbacks.onGraphUpdate?.(graph);

      // 5. Transactional Memory Update
      this.setStage('memory_update', 'Writing frame facts to local IndexedDB...');

      const workspaceRecord: WorkspaceRecord = {
        workspaceId: this.currentWorkspaceId,
        domainId: this.currentDomainId,
        name: `Workspace (${this.currentDomainId})`,
        createdAt: timestamp,
      };

      const sequenceRecord: SequenceRecord = {
        sequenceId: this.currentSequenceId,
        workspaceId: this.currentWorkspaceId,
        cameraId: 'cam_fixed_01',
        viewpoint: 'overhead_desk',
        createdAt: timestamp,
      };

      const thumbnailDataUrl = await imageSourceToDataUrl(imageSource, imageBlob);

      const frameRecord: FrameRecord = {
        frameId,
        sequenceId: this.currentSequenceId,
        workspaceId: this.currentWorkspaceId,
        frameIndex: this.frameCount,
        timestamp,
        imageWidth: sggResult.imageWidth,
        imageHeight: sggResult.imageHeight,
        thumbnailDataUrl,
        filename,
        status: 'completed',
      };

      await MemoryRepository.saveObservationFrameTransaction({
        workspace: workspaceRecord,
        sequence: sequenceRecord,
        frame: frameRecord,
        newInstances,
        updatedInstances,
        observations,
        relationships: relationshipFacts,
        events,
        ledger,
        edgeTracks,
      });

      this.callbacks.onMemoryUpdate?.(ledger);
      this.setStage('ready_for_query', `${decision.reason}. Ready for questions.`);
      return { sggResult, graph, ledger };
    } catch (err: any) {
      this.setStage('error', err.message || String(err));
      this.callbacks.onError?.(err.message || String(err));
      throw err;
    }
  }

  /**
   * Execute natural language query with deterministic reasoning and selective VLM fallback.
   */
  async answerQuery(
    queryText: string,
    context?: ConversationContext,
    scope: QueryScope = 'current',
    forceVLM?: boolean,
    forceSGG?: boolean,
    selectedFrameIds?: string[]
  ): Promise<NLQResult> {
    try {
      const isDirectSgg =
        forceSGG === true ||
        scope === 'sgg' ||
        /^\s*\/(sgg|graph)\b/i.test(queryText);

      const isDirectVlm =
        !isDirectSgg &&
        (forceVLM === true ||
          scope === 'vlm' ||
          /^\s*\/(visual|vlm|inspect|image)\b/i.test(queryText));

      const cleanQueryText = queryText
        .replace(/^\s*\/(sgg|graph)\s+/i, '')
        .replace(/^\s*\/(visual|vlm|inspect|image)\s+/i, '')
        .trim() || queryText;

      this.setStage('query_parsing', `Understanding query: "${cleanQueryText}"`);
      const activeInstances = await MemoryRepository.getInstances(this.currentWorkspaceId);
      const plan = this.parser.parseQuery(
        cleanQueryText,
        activeInstances,
        context,
        isDirectSgg ? 'sgg' : (isDirectVlm ? 'vlm' : scope)
      );
      if (isDirectSgg) {
        plan.forceSGG = true;
      }
      if (isDirectVlm) {
        plan.forceVLM = true;
      }

      this.setStage('graph_memory_reasoning', 'Searching scene graph & memory...');
      const nlqResult = await QueryExecutor.executeQuery(
        plan,
        this.currentGraph,
        this.currentWorkspaceId,
        this.currentImageSource || this.currentImageBitmap,
        selectedFrameIds
      );

      if (isDirectSgg) {
        nlqResult.requiresVLM = false;
        nlqResult.reasoningTrace.push('Forced SGG mode: SmolVLM fallback bypassed; answering strictly from Scene Graph.');
        if (
          nlqResult.evidence.source === 'vlm' ||
          nlqResult.certainty === 'provisional' ||
          nlqResult.answer.startsWith('Inspecting visual context')
        ) {
          nlqResult.evidence.source = 'scene_graph';
          nlqResult.certainty = 'insufficient';
          nlqResult.answer = `Scene Graph verification: No confirmed facts for '${cleanQueryText}' are recorded in the structured 2D scene graph.`;
        }
      } else if (isDirectVlm) {
        nlqResult.requiresVLM = true;
        nlqResult.vlmReason = 'User explicitly requested direct visual inspection via SmolVLM.';
        nlqResult.reasoningTrace.push('Manual VLM trigger: Direct visual inspection requested by user.');
      }

      // If sufficient evidence was found in graph/memory, answer directly!
      if (!nlqResult.requiresVLM) {
        this.setStage('answer_ready', 'Answer derived from Scene Graph / Memory');
        this.callbacks.onQueryResult?.(nlqResult);
        return nlqResult;
      }

      // SELECTIVE VLM FALLBACK: Only invoked when Graph/Memory is unresolved
      logMessage('info', 'PipelineOrchestrator', 'Invoking VLM Fallback:', nlqResult.vlmReason);
      this.setStage('vlm_loading', 'Visual reasoning required...');

      if (!this.vlmEngine) {
        this.vlmEngine = new SmolVLMExecuTorchEngine();
      }

      const vlmStatus = await this.vlmEngine.initialize((progress) => {
        this.callbacks.onVlmProgress?.(progress);
      });

      if (!vlmStatus.loaded) {
        // Return clear limitation message if WebGPU unavailable
        const safeResult: NLQResult = {
          ...nlqResult,
          answer: `${nlqResult.answer} (Visual reasoning fallback unavailable: ${vlmStatus.error || 'WebGPU device not available'}).`,
          certainty: 'insufficient',
        };
        this.setStage('answer_ready', 'Completed with visual reasoning limitation noted');
        this.callbacks.onQueryResult?.(safeResult);
        return safeResult;
      }

      this.setStage('vlm_reasoning', 'Inspecting image with SmolVLM-500M...');

      if (!this.currentImageBitmap && !this.currentImageBlob) {
        throw new Error('No current image available for VLM reasoning');
      }

      // Build target-attribute-focused prompt if applicable
      let vlmQueryPrompt = cleanQueryText;
      if (plan.intent === 'object_attribute' && plan.targetObject?.requestedAttribute) {
        const attr = plan.targetObject.requestedAttribute;
        const target = plan.targetObject.mention || 'workspace surface';
        vlmQueryPrompt = `What is the ${attr} of the ${target}? If visible, state its ${attr} clearly. If not clearly visible, say its ${attr} cannot be determined.`;
      }

      const vlmResponse = await this.vlmEngine.answer(
        (this.currentImageBitmap || this.currentImageBlob)!,
        vlmQueryPrompt,
        {
          currentGraph: this.currentGraph,
          activeInstances,
        }
      );

      // Save provisional VLM candidates
      for (const cand of vlmResponse.candidate_relations) {
        const vlmCandidateRecord: VLMCandidate = {
          candidateId: generateId('vlm_cand'),
          frameId: this.currentGraph?.frameId || 'frame_001',
          workspaceId: this.currentWorkspaceId,
          subjectId: cand.subject_id,
          freeTextPredicate: cand.predicate_text,
          canonicalPredicate: cand.canonical_predicate,
          objectId: cand.object_id,
          confidence: cand.confidence,
          evidence: cand.evidence,
          status: 'provisional',
          timestamp: getCurrentIsoTimestamp(),
        };
        await MemoryRepository.saveVlmCandidate(vlmCandidateRecord);
      }

      const hasCandidates = vlmResponse.candidate_relations.length > 0;
      const trace = [...nlqResult.reasoningTrace];
      trace.push('SmolVLM-500M visual inspection completed.');
      trace.push(
        hasCandidates
          ? `Grounded candidate relationship: <${vlmResponse.candidate_relations[0].subject_id}, ${vlmResponse.candidate_relations[0].predicate_text}, ${vlmResponse.candidate_relations[0].object_id}>.`
          : 'Visual inspection concluded with insufficient grounded evidence for target.'
      );

      // Handle attribute answer completeness
      let finalAnswer = vlmResponse.answer;
      if (
        plan.intent === 'object_attribute' &&
        (!vlmResponse.answer || vlmResponse.answer.includes('does not provide conclusive evidence'))
      ) {
        const attr = plan.targetObject?.requestedAttribute || 'attribute';
        const target = plan.targetObject?.mention || 'target object';
        if (vlmResponse.unresolved || !hasCandidates) {
          finalAnswer = `I can inspect the workspace context, but the ${attr} of '${target}' cannot be determined confidently from this observation.`;
        }
      }

      // Strictly DO NOT set targetBbox or attach frame coordinates for VLM answers.
      // SGG model is the sole authority for bounding boxes and frame geometry.
      // VLM only records unlocalized symbolic facts in memory without disrupting SGG boxes.
      const finalResult: NLQResult = {
        queryPlan: plan,
        answer: finalAnswer,
        evidence: {
          source: 'vlm',
          workspaceId: this.currentWorkspaceId,
          frameIds: this.currentGraph ? [this.currentGraph.frameId] : [],
          timestamps: this.currentGraph ? [this.currentGraph.timestamp] : [],
          objectInstanceIds: vlmResponse.candidate_relations.map((r) => r.subject_id),
          relationshipIds: [],
          confidence: hasCandidates ? (vlmResponse.candidate_relations[0]?.confidence ?? 0.75) : 0.1,
          explanation: hasCandidates
            ? `Visual reasoning identified candidate presence in RGB image context without bounding box localization.`
            : `Visual reasoning found no conclusive evidence for target entity in current observation.`,
          provisional: true,
          targetBbox: null, // Strictly null: VLM never places a bounding box on the image
        },
        requiresVLM: false,
        certainty: vlmResponse.unresolved ? 'insufficient' : hasCandidates ? 'provisional' : 'insufficient',
        reasoningTrace: trace,
        followUpSuggestions: [
          `Where is the ${plan.targetObject?.mention || 'object'}?`,
          `What is beside the ${plan.targetObject?.mention || 'object'}?`,
          `What color is the ${plan.targetObject?.mention || 'object'}?`,
        ],
      };

      this.setStage('answer_ready', 'Answer derived from SmolVLM-500M visual reasoning');
      this.callbacks.onQueryResult?.(finalResult);
      return finalResult;
    } catch (err: any) {
      this.setStage('error', err.message || String(err));
      this.callbacks.onError?.(err.message || String(err));
      throw err;
    }
  }

  /** Observation record for an object carried by memory (reused or held), not re-detected. */
  private memoryObservation(
    o: MemObject,
    inst: PersistentObjectInstance | undefined,
    frameId: string,
    timestamp: string,
    reason: 'memory_reuse' | 'memory_hold'
  ): ObjectObservation {
    return {
      annotationId: generateId('ann'),
      frameId,
      instanceId: o.instanceId,
      categoryId: inst?.categoryId || o.label,
      bbox: o.bbox,
      visibility: 'visible',
      attributes: inst?.attributes || { color: null, type: null },
      confidence: o.confidence,
      source: 'memory',
      timestamp,
      visualDescriptor: inst?.latestVisualDescriptor,
      associationConfidence: 1,
      associationReason: reason,
    };
  }

  /**
   * Builds the per-frame SGG view (objects + relations) from the committed memory
   * snapshot, so the UI shows exactly what memory holds: detected objects keep
   * their detection IDs, remembered/held objects get stable `mem_` IDs.
   */
  private resultFromSnapshot(
    commit: CommitResult,
    frameId: string,
    detectionOfInstance: Map<string, string>,
    base?: SGGInferenceResult
  ): SGGInferenceResult {
    const snap = commit.snapshot;
    const detId = (instanceId: string) => detectionOfInstance.get(instanceId) || `mem_${instanceId}`;
    const baseObjects = new Map((base?.objects || []).map((o) => [o.detectionId, o]));
    const objects: SGGObjectDetection[] = [];
    for (const o of snap.objects) {
      if (!o.bbox) continue;
      const id = detId(o.instanceId);
      const fromModel = baseObjects.get(id);
      const status = o.status === 'missing' ? undefined : (o.status as SGGObjectDetection['memoryStatus']);
      if (fromModel) {
        objects.push({ ...fromModel, bbox: o.bbox, instanceId: o.instanceId, frameId, memoryStatus: status });
      } else {
        objects.push({
          detectionId: id,
          instanceId: o.instanceId,
          frameId,
          modelLabel: o.label,
          projectCategory: o.label,
          bbox: o.bbox,
          confidence: Math.round(o.confidence * 1000) / 1000,
          attributes: { color: null, type: null },
          associationConfidence: 1,
          associationReason: commit.mode === 'reuse' ? 'memory_reuse' : 'memory_hold',
          memoryStatus: status,
        });
      }
    }
    // Keep surface detections (they anchor "on table" relations in the UI)
    for (const o of base?.objects || []) {
      if (o.instanceId === WORKSPACE_SURFACE_ENTITY.instanceId && !objects.some((x) => x.detectionId === o.detectionId)) {
        objects.push({ ...o, frameId });
      }
    }
    const relationships: SGGRelation[] = snap.edges.map((e) => ({
      relationId: generateId('rel'),
      subjectDetectionId: detId(e.subjectId),
      objectDetectionId: detId(e.objectId),
      predicateModelLabel: e.predicate,
      canonicalPredicate: e.predicate as CanonicalPredicate,
      confidence: e.confidence,
      source: e.status === 'preserved' ? 'memory' : 'reactpp',
      provisional: e.confidence < 0.2,
      frameId,
      memoryStatus: e.status === 'preserved' || e.status === 'reconfirmed' || e.status === 'added' ? e.status : undefined,
    }));
    return {
      frameId,
      modelId: 'react_pp',
      modelVariant: base?.modelVariant || 'yolo12n',
      executionProvider: base?.executionProvider || 'wasm',
      imageWidth: snap.imageWidth,
      imageHeight: snap.imageHeight,
      objects,
      relationships,
      timings: base?.timings || { preprocessMs: 0, inferenceMs: 0, postprocessMs: 0, totalMs: 0 },
    };
  }

  async dispose(): Promise<void> {
    await this.sggEngine.dispose();
    if (this.vlmEngine) {
      await this.vlmEngine.dispose();
    }
    this.setStage('idle', 'Pipeline disposed');
  }
}
