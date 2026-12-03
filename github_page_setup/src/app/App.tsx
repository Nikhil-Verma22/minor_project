/**
 * Main Application Component.
 * Dense 3-column workbench layout:
 * - Header (52px): brand, workspace domain select, upload images
 * - Left rail (256px): Sequence timeline merged with history actions
 * - Center pane: Image viewer with SVG overlay and focus strip
 * - Right column (400px): Tabbed Inspector (36%) + Workspace Assistant (64%)
 * - Status bar (30px): Detector, Memory, Visual model status + Diagnostics popover
 */

import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Image as ImageIcon, List, MessageSquare, PanelLeft, Upload } from 'lucide-react';
import { ModelStatus } from '../components/ModelStatus';
import { WorkspaceObservation, FrameObservationData } from '../components/WorkspaceObservation';
import { FrameSelector, FrameItem } from '../components/FrameSelector';
import { InspectorPanel } from '../components/InspectorPanel';
import { WorkspaceAssistant } from '../components/WorkspaceAssistant';
import { DiagnosticsPanel } from '../components/DiagnosticsPanel';
import { PipelineOrchestrator } from '../pipeline/pipelineOrchestrator';
import { MemoryRepository } from '../memory/memoryRepository';
import { SGGInferenceResult, SGGObjectDetection, SGGRelation, ModelStatus as SggStatus } from '../models/sgg/SGGEngine';
import { VLMStatus } from '../models/vlm/VLMEngine';
import { NLQResult, ConversationContext, QueryScope } from '../nlq/queryTypes';
import { FrameRecord, PersistentObjectInstance } from '../memory/memoryTypes';
import { PipelineStage } from '../pipeline/pipelineTypes';
import { buildEntityColorMap } from '../utils/colors';
import { VocabularyAdapter } from '../models/sgg/vocabularyAdapter';
import { getSelectedFrameData } from '../utils/frameSelection';
import { sessionLogger } from '../logging/sessionLogger';
import { WORKSPACE_DOMAINS } from '../config/workspaceDomains';
import { MemoryLedgerRecord, EdgeTrackRecord } from '../memory/memoryTypes';
import { InspectorTab } from '../components/InspectorPanel';
import { buildDemoFiles } from '../utils/demoSequence';

const DOMAIN_DISPLAY_LABELS: Record<string, string> = {
  student_workspace: 'Student workspace',
  home_office_workspace: 'Home office',
  art_craft_workspace: 'Art and craft',
  electronics_maker_workspace: 'Electronics maker',
  repair_maintenance_workspace: 'Repair and maintenance',
};

export const App: React.FC = () => {
  const orchestratorRef = useRef<PipelineOrchestrator | null>(null);
  const headerUploadInputRef = useRef<HTMLInputElement>(null);
  const mainRef = useRef<HTMLElement>(null);
  const sideRef = useRef<HTMLDivElement>(null);

  // VS Code-style Pane Toggles & Resizable Split Dimensions
  const [showSequence, setShowSequence] = useState<boolean>(true);
  const [showViewer, setShowViewer] = useState<boolean>(true);
  const [showInspector, setShowInspector] = useState<boolean>(true);
  const [showAssistant, setShowAssistant] = useState<boolean>(true);
  const [railWidth, setRailWidth] = useState<number>(256);
  const [sideWidth, setSideWidth] = useState<number>(400);
  const [inspectorRatio, setInspectorRatio] = useState<number>(0.36);
  const [draggingSash, setDraggingSash] = useState<'rail' | 'side' | 'inspector' | null>(null);

  // Model & Pipeline State
  const [sggStatus, setSggStatus] = useState<SggStatus>({
    loaded: false,
    provider: 'unavailable',
    variant: 'yolo12n',
  });
  const [vlmStatus, setVlmStatus] = useState<VLMStatus>({
    loaded: false,
    provider: 'unavailable',
  });
  const [pipelineStage, setPipelineStage] = useState<PipelineStage>('idle');

  // Workspace & Domain State
  const [selectedDomain, setSelectedDomain] = useState<string>('student_workspace');
  const [workspaceId] = useState<string>('ws_default');
  const [currentImageSrc] = useState<string | null>(null);
  const [imgDimensions, setImgDimensions] = useState<{ width: number; height: number }>({
    width: 0,
    height: 0,
  });

  // Scene Graph & Results
  const [sggResult, setSggResult] = useState<SGGInferenceResult | null>(null);
  const [queryResult, setQueryResult] = useState<NLQResult | null>(null);

  // Interaction State
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [isDiagnosticsOpen, setIsDiagnosticsOpen] = useState<boolean>(false);

  // Global Drag-and-Drop State
  const [isGlobalDragging, setIsGlobalDragging] = useState(false);
  const dragCounterRef = useRef(0);

  // Multi-Frame Sequence, Active Viewer Frame & Answer Selection State
  const [frames, setFrames] = useState<FrameRecord[]>([]);
  const [instances, setInstances] = useState<PersistentObjectInstance[]>([]);
  const [activeFrameId, setActiveFrameId] = useState<string | null>(null);
  const [selectedFrameIds, setSelectedFrameIds] = useState<string[]>([]);
  const [frameCache, setFrameCache] = useState<Map<string, FrameObservationData>>(new Map());

  // Selective Scene-Graph Memory state
  const [memoryLedger, setMemoryLedger] = useState<MemoryLedgerRecord[]>([]);
  const [edgeTracks, setEdgeTracks] = useState<EdgeTrackRecord[]>([]);
  const [memoryEnabled, setMemoryEnabled] = useState<boolean>(() => {
    try {
      return localStorage.getItem('selective_memory_enabled') !== 'false';
    } catch {
      return true;
    }
  });
  const [showChangeOverlay, setShowChangeOverlay] = useState<boolean>(true);
  const [inspectorTab, setInspectorTab] = useState<InspectorTab | undefined>(undefined);
  const [demoRunning, setDemoRunning] = useState<boolean>(false);
  const memoryByFrame = useMemo(() => new Map(memoryLedger.map((l) => [l.frameId, l])), [memoryLedger]);

  // Initialize pipeline orchestrator on mount
  useEffect(() => {
    sessionLogger.info('application', 'APP_INITIALIZED', 'Workspace Retrieval Application mounted', {
      workspaceId,
      selectedDomain,
      userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : 'Unknown',
    });

    const orchestrator = new PipelineOrchestrator({
      onStageChange: (stage) => {
        setPipelineStage(stage);
      },
      onSggResult: (res) => {
        setSggResult(res);
        setImgDimensions({ width: res.imageWidth, height: res.imageHeight });
        sessionLogger.info(
          'inference',
          'INFERENCE_COMPLETED',
          `SGG completed for frame ${res.frameId}: ${res.objects.length} objects, ${res.relationships.length} relations`,
          {
            frameId: res.frameId,
            objectCount: res.objects.length,
            relationCount: res.relationships.length,
            executionProvider: res.executionProvider,
            timings: res.timings,
          }
        );
      },
      onGraphUpdate: () => {
        refreshMemoryState();
      },
      onMemoryUpdate: (ledger) => {
        sessionLogger.info('memory', 'MEMORY_COMMITTED', `${ledger.mode.toUpperCase()} update for frame ${ledger.frameIndex}: ${ledger.reason}`, {
          frameId: ledger.frameId,
          mode: ledger.mode,
          sggSkipped: ledger.sggSkipped,
          changedRatio: ledger.change?.rawChangedRatio ?? null,
          stats: ledger.stats,
        });
      },
      onQueryResult: (res) => {
        setQueryResult(res);
        if (res.evidence.source === 'vlm') {
          setVlmStatus((prev) => ({ ...prev, loaded: true, provider: 'webgpu' }));
        }
        sessionLogger.info('query', 'QUERY_COMPLETED', `Query answered (${res.evidence.source}): "${res.answer}"`, {
          intent: res.queryPlan?.intent,
          source: res.evidence.source,
          evidenceObjectIds: res.evidence.objectInstanceIds,
          evidenceFrameIds: res.evidence.frameIds,
          answer: res.answer,
        });
      },
      onError: (err: unknown) => {
        const message =
          err && typeof err === 'object' && 'message' in err
            ? String((err as { message: unknown }).message)
            : String(err);
        const stack =
          err && typeof err === 'object' && 'stack' in err
            ? String((err as { stack: unknown }).stack)
            : undefined;
        sessionLogger.error('error', 'PIPELINE_ERROR', `Pipeline error: ${message}`, {
          error: message,
          stack,
        });
        console.error('[App] Pipeline error:', err);
      },
    });

    orchestratorRef.current = orchestrator;
    orchestrator.setMemoryPolicy({ enabled: memoryEnabled });

    orchestrator.initialize(workspaceId, selectedDomain).then((status) => {
      setSggStatus(status);
      sessionLogger.info('application', 'MODEL_INITIALIZED', `SGG model initialized on ${status.provider}`, {
        provider: status.provider,
        loaded: status.loaded,
      });
    });

    refreshMemoryState(true);

    return () => {
      orchestrator.dispose();
      sessionLogger.info('application', 'APP_DISPOSED', 'Application unmounted');
    };
  }, []);

  // Synchronize logger context with active frame selection
  useEffect(() => {
    sessionLogger.setContext({
      workspaceId,
      selectedFrameIds,
    });
  }, [workspaceId, selectedFrameIds]);

  const refreshMemoryState = async (autoSelectLatest = false) => {
    try {
      const fList = await MemoryRepository.getFrames(workspaceId);
      const iList = await MemoryRepository.getInstances(workspaceId);
      const [ledgerRows, trackRows] = await Promise.all([
        MemoryRepository.getLedger(workspaceId),
        MemoryRepository.getEdgeTracks(workspaceId),
      ]);
      setFrames(fList);
      setInstances(iList);
      setMemoryLedger(ledgerRows);
      setEdgeTracks(trackRows);

      // Hydrate frame cache for any newly discovered frames
      const missingFrames = fList.filter((f) => !frameCache.has(f.frameId));
      if (missingFrames.length > 0) {
        const entries = await Promise.all(
          missingFrames.map(async (f): Promise<[string, FrameObservationData]> => {
            const obs = await MemoryRepository.getObservationsForFrame(f.frameId);
            const rels = await MemoryRepository.getRelationshipsForFrame(f.frameId);
            const sggObjs: SGGObjectDetection[] = obs.map((o) => {
              const cleanLabel = o.categoryId.replace(/_[0-9]+$/, '');
              const mapped = VocabularyAdapter.mapObjectCategory(cleanLabel);
              return {
                detectionId: o.annotationId,
                instanceId: o.instanceId,
                frameId: f.frameId,
                modelLabel: cleanLabel,
                projectCategory: mapped.mapped ? mapped.projectCategory : null,
                bbox: o.bbox || [0, 0, 0, 0],
                confidence: o.confidence || 0.9,
                attributes: o.attributes,
                associationReason: o.associationReason,
                memoryStatus: o.associationReason === 'memory_hold' ? 'held' : undefined,
              };
            });
            const sggRels: SGGRelation[] = rels.map((r) => ({
              relationId: r.relationshipId,
              subjectDetectionId: r.subjectId,
              predicateModelLabel: r.predicate,
              canonicalPredicate: r.predicate,
              objectDetectionId: r.objectId,
              confidence: r.confidence,
              source: r.source as SGGRelation['source'],
              provisional: r.provisional,
              frameId: f.frameId,
              memoryStatus: r.memoryStatus,
            }));

            return [
              f.frameId,
              {
                frameId: f.frameId,
                frameIndex: f.frameIndex,
                timestamp: f.timestamp,
                imageSrc: f.thumbnailDataUrl || '',
                imgWidth: f.imageWidth,
                imgHeight: f.imageHeight,
                objects: sggObjs,
                relationships: sggRels,
              },
            ];
          })
        );

        setFrameCache((prevCache) => {
          const nextCache = new Map(prevCache);
          entries.forEach(([k, v]) => {
            nextCache.set(k, v);
          });
          // Ensure existing cached entries reflect authoritative frameIndex order
          fList.forEach((f) => {
            const existing = nextCache.get(f.frameId);
            if (existing && existing.frameIndex !== f.frameIndex) {
              nextCache.set(f.frameId, { ...existing, frameIndex: f.frameIndex });
            }
          });
          return nextCache;
        });
      }

      if (fList.length > 0) {
        const latestId = fList[fList.length - 1].frameId;
        if (autoSelectLatest && selectedFrameIds.length === 0) {
          setSelectedFrameIds([latestId]);
          setActiveFrameId(latestId);
        } else {
          setActiveFrameId((prev) =>
            prev && fList.some((f) => f.frameId === prev) ? prev : null
          );
        }
      } else {
        setActiveFrameId(null);
      }
    } catch (err) {
      console.error('Failed to load memory state:', err);
    }
  };

  const handleImageSelected = (fileOrBlob: File | Blob, name = 'uploaded_image.jpg') => {
    const file =
      fileOrBlob instanceof File
        ? fileOrBlob
        : new File([fileOrBlob], name, { type: fileOrBlob.type || 'image/jpeg' });
    addImagesToObservationSequence([file]);
  };

  const handleDomainChange = (domainId: string) => {
    setSelectedDomain(domainId);
    orchestratorRef.current?.initialize(workspaceId, domainId);
    sessionLogger.info('application', 'DOMAIN_CHANGED', `Domain switched to ${domainId}`);
  };

  const processSingleImage = async (fileOrBlob: File | Blob, filename: string): Promise<string | null> => {
    if (!orchestratorRef.current) return null;
    const url = URL.createObjectURL(fileOrBlob);

    const img = new Image();
    img.crossOrigin = 'anonymous';
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error(`Failed to load image '${filename}' for inference`));
      img.src = url;
      if (img.complete) resolve();
    });

    const res = await orchestratorRef.current.processImage(img, fileOrBlob, filename);
    const frameId = res.graph.frameId;

    const frameData: FrameObservationData = {
      frameId,
      frameIndex: res.graph.nodes.length > 0 ? frames.length + 1 : 1,
      timestamp: res.graph.timestamp,
      imageSrc: url,
      imgWidth: res.sggResult.imageWidth,
      imgHeight: res.sggResult.imageHeight,
      objects: res.sggResult.objects.map((o) => ({ ...o, frameId })),
      relationships: res.sggResult.relationships.map((r) => ({ ...r, frameId })),
    };

    setFrameCache((prev) => new Map(prev).set(frameId, frameData));
    await refreshMemoryState();
    return frameId;
  };

  const addImagesToObservationSequence = async (files: FileList | File[]): Promise<string[]> => {
    const fileArray = Array.from(files);
    if (fileArray.length === 0 || !orchestratorRef.current) return [];

    const newlyAddedFrameIds: string[] = [];
    const uploadBatchId = `batch_${Date.now()}`;
    const validExtensions = ['.png', '.jpg', '.jpeg', '.webp'];

    sessionLogger.info('upload', 'UPLOAD_BATCH_STARTED', `Starting upload of ${fileArray.length} image(s)`, {
      batchId: uploadBatchId,
      fileCount: fileArray.length,
      filenames: fileArray.map((f) => f.name),
    });

    for (let i = 0; i < fileArray.length; i++) {
      const file = fileArray[i];
      const fileName = file.name || `uploaded_image_${i + 1}.jpg`;
      const ext = fileName.includes('.')
        ? fileName.substring(fileName.lastIndexOf('.')).toLowerCase()
        : '';
      const isValid = file.type.startsWith('image/') || validExtensions.includes(ext);

      if (!isValid) {
        sessionLogger.warn('upload', 'IMAGE_VALIDATION_FAILED', `Unsupported file type for '${fileName}'`, {
          filename: fileName,
          type: file.type,
          size: file.size,
        });
        continue;
      }

      sessionLogger.info(
        'upload',
        'IMAGE_UPLOAD_STARTED',
        `Ingesting image '${fileName}' (${Math.round(file.size / 1024)} KB)`,
        {
          batchId: uploadBatchId,
          filename: fileName,
          type: file.type,
          sizeBytes: file.size,
        }
      );

      try {
        const fId = await processSingleImage(file, fileName);
        if (fId) {
          newlyAddedFrameIds.push(fId);
          sessionLogger.info('upload', 'IMAGE_UPLOAD_COMPLETED', `Successfully stored frame ${fId} for '${fileName}'`, {
            frameId: fId,
            filename: fileName,
          });
        }
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        sessionLogger.error('upload', 'IMAGE_UPLOAD_FAILED', `Failed to process image '${fileName}': ${message}`, {
          filename: fileName,
          error: message,
        });
        console.error(`Error processing file ${fileName}:`, err);
      }
    }

    if (newlyAddedFrameIds.length > 0) {
      setSelectedFrameIds(newlyAddedFrameIds);
      setActiveFrameId(newlyAddedFrameIds[newlyAddedFrameIds.length - 1]);
      sessionLogger.info(
        'frame',
        'FRAME_SELECTION_CHANGED',
        `Active selection updated to ${newlyAddedFrameIds.length} newly added frame(s)`,
        { selectedFrameIds: newlyAddedFrameIds }
      );
    }

    return newlyAddedFrameIds;
  };

  const handleDeleteFrame = async (frameId: string) => {
    try {
      sessionLogger.info('deletion', 'FRAME_DELETION_STARTED', `Deleting frame ${frameId}`, { frameId });
      await MemoryRepository.deleteFrame(frameId);

      setFrameCache((prev) => {
        const next = new Map(prev);
        next.delete(frameId);
        return next;
      });

      const nextSelected = selectedFrameIds.filter((id) => id !== frameId);
      setSelectedFrameIds(nextSelected);
      sessionLogger.info('deletion', 'FRAME_DELETED', `Frame ${frameId} removed from memory and timeline`, {
        deletedFrameId: frameId,
        remainingSelectedFrameIds: nextSelected,
      });

      if (nextSelected.length === 0) {
        setActiveFrameId(null);
      } else if (activeFrameId === frameId) {
        setActiveFrameId(nextSelected[nextSelected.length - 1]);
      }

      await refreshMemoryState(false);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      sessionLogger.error('deletion', 'FRAME_DELETION_FAILED', `Failed to delete frame ${frameId}: ${message}`, {
        frameId,
        error: message,
      });
      console.error(`Failed to delete frame ${frameId}:`, err);
    }
  };

  const handleActivateFrame = (frameId: string) => {
    setActiveFrameId(frameId);
    setSelectedId(null);
    setHoveredId(null);
  };

  const handleToggleFrameSelect = (frameId: string) => {
    const next = selectedFrameIds.includes(frameId)
      ? selectedFrameIds.filter((id) => id !== frameId)
      : [...selectedFrameIds, frameId];

    setSelectedFrameIds(next);

    if (next.length === 0) {
      setActiveFrameId(null);
    } else if (next.length === 1) {
      setActiveFrameId(next[0]);
    } else if (!activeFrameId || !next.includes(activeFrameId)) {
      setActiveFrameId(next[next.length - 1]);
    }

    sessionLogger.info('frame', 'FRAME_SELECTION_CHANGED', `Frame selection toggled: ${next.length} frame(s) active`, {
      toggledFrameId: frameId,
      previousFrameIds: selectedFrameIds,
      selectedFrameIds: next,
      selectedFrameCount: next.length,
    });
  };

  const handleSelectAllFrames = () => {
    const allIds = frames.map((f) => f.frameId);
    setSelectedFrameIds(allIds);
    if (allIds.length > 0 && (!activeFrameId || !allIds.includes(activeFrameId))) {
      setActiveFrameId(allIds[allIds.length - 1]);
    }
    sessionLogger.info('frame', 'FRAME_SELECTION_CHANGED', `Selected all ${allIds.length} frames`, {
      selectedFrameIds: allIds,
    });
  };

  const handleClearFrameSelection = () => {
    setSelectedFrameIds([]);
    setActiveFrameId(null);
    setSelectedId(null);
    setHoveredId(null);
    sessionLogger.info('frame', 'FRAME_SELECTION_CHANGED', 'Cleared frame selection (0 active frames)', {
      selectedFrameIds: [],
    });
  };

  const handleAskQuery = async (
    queryText: string,
    context?: ConversationContext,
    scope?: QueryScope,
    forceVLM?: boolean,
    forceSGG?: boolean,
    activeIds?: string[]
  ) => {
    if (!orchestratorRef.current) return;
    const framesToQuery = activeIds || selectedFrameIds;

    sessionLogger.info('query', 'QUERY_SUBMITTED', `User query submitted: "${queryText}"`, {
      queryText,
      selectedFrameIdsAtSubmission: selectedFrameIds,
      selectedFrameIdsUsedByExecutor: framesToQuery,
      forceVLM,
      forceSGG,
      scope,
    });

    try {
      await orchestratorRef.current.answerQuery(
        queryText,
        context,
        scope,
        forceVLM,
        forceSGG,
        framesToQuery
      );
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      sessionLogger.error('query', 'QUERY_FAILED', `Query failed: ${message}`, {
        queryText,
        framesToQuery,
        error: message,
      });
      console.error('Error executing query:', err);
    }
  };

  const handleSelectHistoricalFrame = async (frameId: string, targetObjectId?: string) => {
    setActiveFrameId(frameId);
    setSelectedFrameIds([frameId]);
    sessionLogger.info('frame', 'FRAME_SELECTION_CHANGED', `Historical frame focused: ${frameId}`, {
      selectedFrameIds: [frameId],
      targetObjectId,
    });

    if (targetObjectId) {
      setSelectedId(targetObjectId);
    } else {
      setSelectedId(null);
    }
  };

  const handleClearMemory = async () => {
    sessionLogger.info('memory', 'MEMORY_CLEARED', 'Cleared all workspace memory');
    await MemoryRepository.clearWorkspace(workspaceId);
    orchestratorRef.current?.setWorkspace(workspaceId, selectedDomain);
    setMemoryLedger([]);
    setEdgeTracks([]);
    setFrameCache(new Map());
    setSelectedFrameIds([]);
    setActiveFrameId(null);
    setQueryResult(null);
    setSelectedId(null);
    setHoveredId(null);
    await refreshMemoryState();
  };

  const handleToggleMemory = (enabled: boolean) => {
    setMemoryEnabled(enabled);
    try {
      localStorage.setItem('selective_memory_enabled', String(enabled));
    } catch {
      /* storage unavailable */
    }
    orchestratorRef.current?.setMemoryPolicy({ enabled });
    sessionLogger.info('memory', 'MEMORY_POLICY_CHANGED', `Selective memory ${enabled ? 'enabled' : 'disabled (baseline)'}`, { enabled });
  };

  /** Clears memory and plays the fixed-camera desk sequence through the pipeline. */
  const handleRunDemo = async () => {
    if (demoRunning) return;
    if (frames.length > 0 && !window.confirm('Play the desk demo? This clears the current frames and memory.')) return;
    setDemoRunning(true);
    try {
      if (frames.length > 0) await handleClearMemory();
      setInspectorTab('memory');
      const files = await buildDemoFiles(2);
      await addImagesToObservationSequence(files);
    } finally {
      setDemoRunning(false);
    }
  };

  // Sequence items for left rail
  const frameItems: FrameItem[] = useMemo(() => {
    return frames.map((f) => {
      const cached = frameCache.get(f.frameId);
      return {
        frameId: f.frameId,
        frameIndex: f.frameIndex,
        timestamp: f.timestamp,
        imageWidth: f.imageWidth,
        imageHeight: f.imageHeight,
        thumbnailDataUrl: f.thumbnailDataUrl,
        imageSrc: cached?.imageSrc || f.thumbnailDataUrl,
        status: f.status || 'completed',
        objectCount: cached?.objects.length,
        relationCount: cached?.relationships.length,
      };
    });
  }, [frames, frameCache]);

  const frameSelectionContext = useMemo(() => {
    return getSelectedFrameData(frameCache, selectedFrameIds);
  }, [frameCache, selectedFrameIds]);

  const activeObjects = frameSelectionContext.selectedDetections;
  const activeRelationships = frameSelectionContext.selectedRelationships;
  const activeGraph = frameSelectionContext.combinedSceneGraph;
  const selectedFramesData = frameSelectionContext.selectedFrames;

  const resolvedActiveFrameId =
    selectedFrameIds.length === 0
      ? activeFrameId && frameCache.has(activeFrameId)
        ? activeFrameId
        : null
      : selectedFrameIds.length === 1
      ? activeFrameId && selectedFrameIds.includes(activeFrameId) && frameCache.has(activeFrameId)
        ? activeFrameId
        : selectedFrameIds[0]
      : activeFrameId && selectedFrameIds.includes(activeFrameId) && frameCache.has(activeFrameId)
      ? activeFrameId
      : selectedFramesData[0]?.frameId || null;

  const activeFrameData = resolvedActiveFrameId
    ? frameCache.get(resolvedActiveFrameId) || null
    : null;

  // Compute unified category color map across all cached detections
  const entityColors = useMemo(() => {
    const allCachedObjects = Array.from(frameCache.values()).flatMap((f) => f.objects);
    const objectsForColor = allCachedObjects.length > 0 ? allCachedObjects : activeObjects;
    return buildEntityColorMap(objectsForColor, activeGraph?.nodes);
  }, [frameCache, activeObjects, activeGraph]);

  // Global Drag-and-Drop Handlers
  const handleGlobalDragEnter = (e: React.DragEvent) => {
    if (e.dataTransfer.types.includes('Files')) {
      e.preventDefault();
      dragCounterRef.current++;
      setIsGlobalDragging(true);
    }
  };

  const handleGlobalDragOver = (e: React.DragEvent) => {
    if (e.dataTransfer.types.includes('Files')) {
      e.preventDefault();
      e.dataTransfer.dropEffect = 'copy';
    }
  };

  const handleGlobalDragLeave = (e: React.DragEvent) => {
    if (e.dataTransfer.types.includes('Files')) {
      e.preventDefault();
      dragCounterRef.current--;
      if (dragCounterRef.current <= 0) {
        dragCounterRef.current = 0;
        setIsGlobalDragging(false);
      }
    }
  };

  const handleGlobalDrop = (e: React.DragEvent) => {
    if (e.dataTransfer.types.includes('Files')) {
      e.preventDefault();
      dragCounterRef.current = 0;
      setIsGlobalDragging(false);

      if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        addImagesToObservationSequence(e.dataTransfer.files);
      }
    }
  };

  const startSashDrag = (which: 'rail' | 'side' | 'inspector', e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    const startX = e.clientX;
    const startY = e.clientY;
    const initialRail = railWidth;
    const initialSide = sideWidth;
    const initialRatio = inspectorRatio;
    const mainWidth = mainRef.current?.getBoundingClientRect().width || window.innerWidth;
    const sideHeight = sideRef.current?.getBoundingClientRect().height || 600;

    setDraggingSash(which);

    const onMove = (ev: PointerEvent) => {
      if (which === 'rail') {
        const dx = ev.clientX - startX;
        const reserveRight = showViewer ? 280 + (showInspector || showAssistant ? sideWidth : 0) : 260;
        const maxRail = Math.max(200, mainWidth - reserveRight - 20);
        setRailWidth(Math.min(maxRail, Math.max(180, Math.round(initialRail + dx))));
      } else if (which === 'side') {
        const dx = ev.clientX - startX;
        const reserveLeft = (showSequence ? railWidth : 0) + 320;
        const maxSide = Math.max(280, mainWidth - reserveLeft - 20);
        setSideWidth(Math.min(maxSide, Math.max(260, Math.round(initialSide - dx))));
      } else {
        const dy = ev.clientY - startY;
        const minFrac = Math.min(0.45, Math.max(0.18, 120 / sideHeight));
        const maxFrac = Math.max(0.55, Math.min(0.82, 1 - 160 / sideHeight));
        const next = initialRatio + dy / sideHeight;
        setInspectorRatio(Math.min(maxFrac, Math.max(minFrac, next)));
      }
    };

    const onUp = () => {
      setDraggingSash(null);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };

    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
  };

  const showSide = showInspector || showAssistant;
  const noPanesVisible = !showSequence && !showViewer && !showSide;

  const mainGridColumns = useMemo(() => {
    if (noPanesVisible) return 'minmax(0, 1fr)';
    const cols: string[] = [];
    if (showSequence) {
      if (!showViewer && !showSide) {
        cols.push('minmax(0, 1fr)');
      } else {
        cols.push(`${railWidth}px`, '5px');
      }
    }
    if (showViewer) {
      cols.push('minmax(0, 1fr)');
    }
    if (showSide) {
      if (showViewer) {
        cols.push('5px', `${sideWidth}px`);
      } else {
        cols.push('minmax(0, 1fr)');
      }
    }
    return cols.join(' ');
  }, [noPanesVisible, showSequence, showViewer, showSide, railWidth, sideWidth]);

  const sideGridRows = useMemo(() => {
    if (showInspector && showAssistant) {
      return `minmax(120px, ${inspectorRatio}fr) 5px minmax(160px, ${1 - inspectorRatio}fr)`;
    }
    return 'minmax(0, 1fr)';
  }, [showInspector, showAssistant, inspectorRatio]);

  return (
    <div
      style={{ display: 'contents' }}
      onDragEnter={handleGlobalDragEnter}
      onDragOver={handleGlobalDragOver}
      onDragLeave={handleGlobalDragLeave}
      onDrop={handleGlobalDrop}
    >
      {/* Global Drag and Drop Overlay */}
      {isGlobalDragging && (
        <div className="global-drop-overlay" aria-hidden="true">
          <div className="global-drop-box">
            <div className="global-drop-title">Drop photos to add frames</div>
            <div className="global-drop-sub">PNG, JPG, or WebP</div>
          </div>
        </div>
      )}

      {/* Header (52px) */}
      <header className="app-header">
        <div className="header-brand">
          <span className="header-brand-name">Object Retrieval</span>
          <span className="header-brand-note">Runs in your browser</span>
        </div>

        <div className="header-workspace">
          <label htmlFor="workspace-domain-select" className="header-workspace-label">
            Workspace
          </label>
          <select
            id="workspace-domain-select"
            className="wb-select"
            value={selectedDomain}
            onChange={(e) => handleDomainChange(e.target.value)}
            disabled={pipelineStage === 'sgg_running'}
          >
            {WORKSPACE_DOMAINS.map((d) => (
              <option key={d.id} value={d.id}>
                {DOMAIN_DISPLAY_LABELS[d.id] || d.name}
              </option>
            ))}
          </select>
        </div>

        <div className="header-right">
          <span className="header-drop-note">Drop photos anywhere on the page</span>

          {/* VS Code-style Pane Layout Toggles */}
          <div className="header-panes">
            <div className="seg seg--compact" role="group" aria-label="Toggle workbench panels">
              <button
                type="button"
                className="seg-btn"
                aria-pressed={showSequence}
                aria-label="Toggle Sequence panel"
                title="Toggle Sequence panel"
                onClick={() => setShowSequence((v) => !v)}
              >
                <PanelLeft size={13} />
              </button>
              <button
                type="button"
                className="seg-btn"
                aria-pressed={showViewer}
                aria-label="Toggle Frame viewer"
                title="Toggle Frame viewer"
                onClick={() => setShowViewer((v) => !v)}
              >
                <ImageIcon size={13} />
              </button>
              <button
                type="button"
                className="seg-btn"
                aria-pressed={showInspector}
                aria-label="Toggle Objects and Relations list"
                title="Toggle Objects & Relations list"
                onClick={() => setShowInspector((v) => !v)}
              >
                <List size={13} />
              </button>
              <button
                type="button"
                className="seg-btn"
                aria-pressed={showAssistant}
                aria-label="Toggle Chat assistant"
                title="Toggle Chat assistant"
                onClick={() => setShowAssistant((v) => !v)}
              >
                <MessageSquare size={13} />
              </button>
            </div>
          </div>

          <input
            ref={headerUploadInputRef}
            type="file"
            multiple
            accept="image/png,image/jpeg,image/webp"
            className="hidden-input"
            onChange={(e) => {
              if (e.target.files && e.target.files.length > 0) {
                addImagesToObservationSequence(e.target.files);
                e.target.value = '';
              }
            }}
          />
          <button
            type="button"
            className="btn-primary"
            onClick={() => headerUploadInputRef.current?.click()}
            disabled={pipelineStage === 'sgg_running'}
          >
            <Upload size={13} strokeWidth={1.75} />
            <span>Upload images</span>
          </button>
        </div>
      </header>

      {/* Main Dynamic Workbench Stage */}
      <main
        ref={mainRef}
        className={`main ${draggingSash ? 'is-resizing' : ''}`}
        style={{ gridTemplateColumns: mainGridColumns }}
      >
        {noPanesVisible && (
          <div className="workbench-all-hidden">
            <p>All panels are hidden.</p>
            <div className="workbench-restore-row">
              <button type="button" className="btn" onClick={() => setShowSequence(true)}>
                Show Sequence
              </button>
              <button type="button" className="btn" onClick={() => setShowViewer(true)}>
                Show Frame
              </button>
              <button type="button" className="btn" onClick={() => setShowInspector(true)}>
                Show List
              </button>
              <button type="button" className="btn" onClick={() => setShowAssistant(true)}>
                Show Chat
              </button>
            </div>
          </div>
        )}

        {showSequence && (
          <FrameSelector
            frames={frameItems}
            activeFrameId={resolvedActiveFrameId}
            selectedFrameIds={selectedFrameIds}
            onActivateFrame={handleActivateFrame}
            onToggleFrameSelect={handleToggleFrameSelect}
            onSelectAll={handleSelectAllFrames}
            onClearSelection={handleClearFrameSelection}
            onUploadImages={addImagesToObservationSequence}
            onDeleteFrame={handleDeleteFrame}
            onClearMemory={handleClearMemory}
            onClosePane={() => setShowSequence(false)}
            isProcessing={pipelineStage === 'sgg_running'}
          />
        )}

        {showSequence && (showViewer || showSide) && (
          <div
            role="separator"
            tabIndex={0}
            aria-orientation="vertical"
            aria-label="Resize Sequence and Frame panels"
            className={`wb-sash wb-sash--col ${draggingSash === 'rail' ? 'is-dragging' : ''}`}
            onPointerDown={(e) => startSashDrag('rail', e)}
            onDoubleClick={() => setRailWidth(256)}
            onKeyDown={(e) => {
              if (e.key === 'ArrowLeft') setRailWidth((w) => Math.max(180, w - 16));
              if (e.key === 'ArrowRight') setRailWidth((w) => Math.min(480, w + 16));
            }}
          />
        )}

        {showViewer && (
          <WorkspaceObservation
            activeFrameData={activeFrameData}
            selectedFramesData={selectedFramesData}
            activeFrameId={resolvedActiveFrameId}
            onActivateFrame={handleActivateFrame}
            hasFrames={frames.length > 0}
            imageSrc={currentImageSrc}
            imgWidth={imgDimensions.width}
            imgHeight={imgDimensions.height}
            objects={activeObjects}
            relationships={activeRelationships}
            hoveredId={hoveredId}
            onHover={setHoveredId}
            selectedId={selectedId}
            onSelect={setSelectedId}
            colorMap={entityColors.colorMap}
            isEntityMatch={entityColors.isEntityMatch}
            onUploadImages={addImagesToObservationSequence}
            onImageSelected={handleImageSelected}
            onSelectAllFrames={handleSelectAllFrames}
            onClosePane={() => setShowViewer(false)}
            memoryByFrame={memoryByFrame}
            showChangeOverlay={showChangeOverlay}
            onRunDemo={handleRunDemo}
          />
        )}

        {showViewer && showSide && (
          <div
            role="separator"
            tabIndex={0}
            aria-orientation="vertical"
            aria-label="Resize Frame and Right panels"
            className={`wb-sash wb-sash--col ${draggingSash === 'side' ? 'is-dragging' : ''}`}
            onPointerDown={(e) => startSashDrag('side', e)}
            onDoubleClick={() => setSideWidth(400)}
            onKeyDown={(e) => {
              if (e.key === 'ArrowLeft') setSideWidth((w) => Math.min(680, w + 16));
              if (e.key === 'ArrowRight') setSideWidth((w) => Math.max(260, w - 16));
            }}
          />
        )}

        {showSide && (
          <div ref={sideRef} className="side" style={{ gridTemplateRows: sideGridRows }}>
            {showInspector && (
              <InspectorPanel
                activeFrameData={activeFrameData}
                selectedFramesData={selectedFramesData}
                selectedGraph={activeGraph}
                instances={instances}
                allFrames={frames}
                hoveredId={hoveredId}
                onHover={setHoveredId}
                selectedId={selectedId}
                onSelect={setSelectedId}
                colorMap={entityColors.colorMap}
                isEntityMatch={entityColors.isEntityMatch}
                onClosePane={() => setShowInspector(false)}
                initialTab={inspectorTab}
                memory={{
                  ledger: memoryLedger,
                  edgeTracks,
                  memoryEnabled,
                  onToggleMemory: handleToggleMemory,
                  showChangeOverlay,
                  onToggleChangeOverlay: setShowChangeOverlay,
                  onActivateFrame: (id: string) => {
                    setSelectedFrameIds([id]);
                    handleActivateFrame(id);
                  },
                  onRunDemo: handleRunDemo,
                  demoRunning,
                }}
              />
            )}

            {showInspector && showAssistant && (
              <div
                role="separator"
                tabIndex={0}
                aria-orientation="horizontal"
                aria-label="Resize List and Chat panels"
                className={`wb-sash wb-sash--row ${draggingSash === 'inspector' ? 'is-dragging' : ''}`}
                onPointerDown={(e) => startSashDrag('inspector', e)}
                onDoubleClick={() => setInspectorRatio(0.36)}
                onKeyDown={(e) => {
                  if (e.key === 'ArrowUp') setInspectorRatio((r) => Math.max(0.18, r - 0.04));
                  if (e.key === 'ArrowDown') setInspectorRatio((r) => Math.min(0.82, r + 0.04));
                }}
              />
            )}

            {showAssistant && (
              <WorkspaceAssistant
                onAskQuery={handleAskQuery}
                queryResult={queryResult}
                pipelineStage={pipelineStage}
                isEnabled={activeObjects.length > 0 || frames.length > 0}
                onSelectEntity={(id) => setSelectedId(id)}
                onSelectHistoricalFrame={handleSelectHistoricalFrame}
                availableFramesCount={frames.length}
                selectedFrameIds={selectedFrameIds}
                frames={frames.map((f) => ({ frameId: f.frameId, frameIndex: f.frameIndex }))}
                frameCache={frameCache}
                colorMap={entityColors.colorMap}
                onClosePane={() => setShowAssistant(false)}
              />
            )}
          </div>
        )}
      </main>

      {/* Bottom Status Bar (30px) */}
      <ModelStatus
        sggStatus={sggStatus}
        vlmStatus={vlmStatus}
        pipelineStage={pipelineStage}
        instanceCount={instances.length}
        frameCount={frames.length}
        isDiagnosticsOpen={isDiagnosticsOpen}
        onToggleDiagnostics={() => setIsDiagnosticsOpen((v) => !v)}
      />

      {/* Diagnostics Popover */}
      <DiagnosticsPanel
        isOpen={isDiagnosticsOpen}
        onClose={() => setIsDiagnosticsOpen(false)}
        sggResult={sggResult}
        instanceCount={instances.length}
        frameCount={frames.length}
      />
    </div>
  );
};
