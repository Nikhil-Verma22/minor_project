/**
 * InspectorPanel Component.
 * Unifies Detected Objects and 2D Scene Graph into a single tabbed inspector
 * in the top 36% of the right column, with a multi-frame filter dropdown supporting
 * current frame, all selected frames, and per-frame checkbox selection.
 */

import React, { useEffect, useMemo, useRef, useState } from 'react';
import { X } from 'lucide-react';
import { SGGObjectDetection, SGGRelation } from '../models/sgg/SGGEngine';
import { SceneGraph } from '../graph/graphTypes';
import { PersistentObjectInstance, FrameRecord } from '../memory/memoryTypes';
import { CANONICAL_PREDICATES } from '../config/predicates';
import { getCategoryColor, isObjectUnmapped } from '../utils/colors';
import { FrameObservationData } from './WorkspaceObservation';
import { MemoryPanel } from './MemoryPanel';

interface InspectorPanelProps {
  activeFrameData: FrameObservationData | null;
  selectedFramesData: FrameObservationData[];
  selectedGraph: SceneGraph | null;
  instances: PersistentObjectInstance[];
  allFrames: FrameRecord[];
  hoveredId: string | null;
  onHover: (id: string | null) => void;
  selectedId: string | null;
  onSelect: (id: string | null) => void;
  colorMap?: Map<string, string>;
  isEntityMatch?: (id1: string | null | undefined, id2: string | null | undefined) => boolean;
  onClosePane?: () => void;
  /** Selective Scene-Graph Memory view (Memory tab) */
  memory?: Omit<React.ComponentProps<typeof MemoryPanel>, 'frames' | 'activeFrameId'>;
  /** Open the Memory tab when the parent asks (e.g. after the first selective update) */
  initialTab?: InspectorTab;
}

export type InspectorTab = 'objects' | 'relations' | 'memory';
type RelationViewMode = 'list' | 'graph';
type ScopeMode = 'this_frame' | 'all_selected' | 'subset';

function formatPredicateText(raw: string): string {
  return raw.replace(/_/g, ' ').trim().toLowerCase();
}

export const InspectorPanel: React.FC<InspectorPanelProps> = ({
  activeFrameData,
  selectedFramesData,
  selectedGraph,
  instances,
  allFrames,
  hoveredId,
  onHover,
  selectedId,
  onSelect,
  colorMap,
  isEntityMatch,
  onClosePane,
  memory,
  initialTab,
}) => {
  const [activeTab, setActiveTab] = useState<InspectorTab>(initialTab || 'objects');
  useEffect(() => {
    if (initialTab) setActiveTab(initialTab);
  }, [initialTab]);
  const [scopeMode, setScopeMode] = useState<ScopeMode>('this_frame');
  const [excludedFrameIds, setExcludedFrameIds] = useState<Set<string>>(new Set());
  const [predicateFilter, setPredicateFilter] = useState<string>('all');
  const [relationView, setRelationView] = useState<RelationViewMode>('list');
  const [isFilterOpen, setIsFilterOpen] = useState(false);

  const filterRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!isFilterOpen) return;
    const handleOutside = (e: MouseEvent) => {
      if (filterRef.current && !filterRef.current.contains(e.target as Node)) {
        setIsFilterOpen(false);
      }
    };
    const handleEsc = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setIsFilterOpen(false);
    };
    document.addEventListener('mousedown', handleOutside);
    document.addEventListener('keydown', handleEsc);
    return () => {
      document.removeEventListener('mousedown', handleOutside);
      document.removeEventListener('keydown', handleEsc);
    };
  }, [isFilterOpen]);

  const orderedSelectedFrames = useMemo(
    () => [...selectedFramesData].sort((a, b) => a.frameIndex - b.frameIndex),
    [selectedFramesData]
  );

  // Checked frames when using All selected / custom subset
  const includedFrames = useMemo(() => {
    if (scopeMode === 'this_frame') {
      return activeFrameData ? [activeFrameData] : [];
    }
    if (scopeMode === 'all_selected') {
      return orderedSelectedFrames;
    }
    return orderedSelectedFrames.filter((f) => !excludedFrameIds.has(f.frameId));
  }, [scopeMode, activeFrameData, orderedSelectedFrames, excludedFrameIds]);

  const showFrameOrigin = scopeMode !== 'this_frame' && includedFrames.length > 1;

  const checkMatch = (targetId: string | null | undefined, candidateId: string | null | undefined) => {
    if (!targetId || !candidateId) return false;
    if (isEntityMatch) return isEntityMatch(targetId, candidateId);
    return targetId === candidateId;
  };

  const resolveColor = (
    id: string,
    categoryOrLabel?: string | null,
    instanceId?: string | null,
    unmapped: boolean = false
  ): string => {
    const fromMap = colorMap?.get(id) || (instanceId ? colorMap?.get(instanceId) : undefined);
    if (fromMap) return fromMap;
    return getCategoryColor(categoryOrLabel, instanceId || id, !unmapped);
  };

  const instanceMap = useMemo(() => {
    const map = new Map<string, PersistentObjectInstance>();
    instances.forEach((inst) => map.set(inst.instanceId, inst));
    return map;
  }, [instances]);

  const frameIndexMap = useMemo(() => {
    const map = new Map<string, number>();
    allFrames.forEach((f) => map.set(f.frameId, f.frameIndex));
    return map;
  }, [allFrames]);

  // Objects shown for the chosen inspector frames
  const baseObjects = useMemo<SGGObjectDetection[]>(() => {
    const list = includedFrames.flatMap((f) => f.objects);

    return [...list].sort((a, b) => {
      const aSurf = a.instanceId === 'workspace_surface_001';
      const bSurf = b.instanceId === 'workspace_surface_001';
      if (aSurf && !bSurf) return 1;
      if (!aSurf && bSurf) return -1;
      return b.confidence - a.confidence;
    });
  }, [includedFrames]);

  // Relations shown for the chosen inspector frames
  const baseRelations = useMemo(() => {
    const sourceEdges: SGGRelation[] = includedFrames.flatMap((f) => f.relationships);

    if (sourceEdges.length === 0 && selectedGraph && selectedGraph.edges.length > 0 && scopeMode === 'all_selected') {
      return selectedGraph.edges.map((e) => ({
        id: e.id,
        sourceId: e.sourceId,
        targetId: e.targetId,
        predicate: e.predicate,
        confidence: e.confidence,
        frameId: e.frameId,
        observedFrames: e.observedFrames,
      }));
    }

    const objLookup = new Map<string, SGGObjectDetection>();
    const allObjs = includedFrames.flatMap((f) => f.objects);
    allObjs.forEach((o) => {
      objLookup.set(o.detectionId, o);
      if (o.instanceId) objLookup.set(o.instanceId, o);
    });

    return sourceEdges.map((r) => {
      const subj = objLookup.get(r.subjectDetectionId);
      const obj = objLookup.get(r.objectDetectionId);
      return {
        id: r.relationId,
        sourceId: subj?.instanceId || r.subjectDetectionId,
        targetId: obj?.instanceId || r.objectDetectionId,
        subjectDetId: r.subjectDetectionId,
        objectDetId: r.objectDetectionId,
        subjectObj: subj,
        targetObj: obj,
        predicate: (r.canonicalPredicate || r.predicateModelLabel) as string,
        confidence: r.confidence,
        frameId: r.frameId,
        memoryStatus: r.memoryStatus,
      };
    });
  }, [includedFrames, scopeMode, selectedGraph]);

  const filteredRelations = useMemo(() => {
    if (predicateFilter === 'all') return baseRelations;
    return baseRelations.filter((r) => r.predicate === predicateFilter);
  }, [baseRelations, predicateFilter]);

  const lowRelationScores = useMemo(() => {
    if (filteredRelations.length === 0) return false;
    const lowCount = filteredRelations.filter((r) => r.confidence < 0.2).length;
    return lowCount / filteredRelations.length >= 0.5;
  }, [filteredRelations]);

  // Toggle an individual frame checkbox from selected frames
  const handleToggleInspectorFrame = (frameId: string) => {
    const nextExcluded = new Set(excludedFrameIds);
    if (scopeMode === 'this_frame') {
      // Seed checklist from what is currently checked (only activeFrameData), then toggle clicked frame
      orderedSelectedFrames.forEach((f) => {
        if (f.frameId !== activeFrameData?.frameId) {
          nextExcluded.add(f.frameId);
        } else {
          nextExcluded.delete(f.frameId);
        }
      });
    }

    if (nextExcluded.has(frameId)) {
      nextExcluded.delete(frameId);
    } else {
      nextExcluded.add(frameId);
    }

    setExcludedFrameIds(nextExcluded);
    const activeCount = orderedSelectedFrames.filter((f) => !nextExcluded.has(f.frameId)).length;
    if (activeCount === orderedSelectedFrames.length && orderedSelectedFrames.length > 0) {
      setScopeMode('all_selected');
    } else {
      setScopeMode('subset');
    }
  };

  const handleSelectAllInspectorFrames = () => {
    setExcludedFrameIds(new Set());
    setScopeMode('all_selected');
  };

  const handleDeselectAllInspectorFrames = () => {
    setExcludedFrameIds(new Set(orderedSelectedFrames.map((f) => f.frameId)));
    setScopeMode('subset');
  };

  const filterButtonLabel = useMemo(() => {
    if (activeTab === 'relations' && predicateFilter !== 'all') {
      return formatPredicateText(predicateFilter);
    }
    if (scopeMode === 'this_frame') {
      return 'This frame';
    }
    if (orderedSelectedFrames.length === 0) {
      return 'No frames';
    }
    if (scopeMode === 'all_selected' || includedFrames.length === orderedSelectedFrames.length) {
      return 'All selected';
    }
    if (includedFrames.length === 0) {
      return 'No frames';
    }
    if (includedFrames.length === 1) {
      return `Frame ${includedFrames[0].frameIndex}`;
    }
    return `Frames ${includedFrames.map((f) => f.frameIndex).join(', ')}`;
  }, [activeTab, predicateFilter, scopeMode, orderedSelectedFrames, includedFrames]);

  // Unique nodes for SVG graph view scoped to baseRelations/baseObjects
  const graphNodes = useMemo(() => {
    const map = new Map<string, { id: string; label: string; isSurface: boolean; color: string }>();
    baseObjects.forEach((o) => {
      const id = o.instanceId || o.detectionId;
      if (!map.has(id)) {
        const unmapped = isObjectUnmapped(o);
        map.set(id, {
          id,
          label: id,
          isSurface: id === 'workspace_surface_001',
          color: resolveColor(o.detectionId, o.projectCategory || o.modelLabel, id, unmapped),
        });
      }
    });
    filteredRelations.forEach((r) => {
      if (!map.has(r.sourceId)) {
        map.set(r.sourceId, {
          id: r.sourceId,
          label: r.sourceId,
          isSurface: r.sourceId === 'workspace_surface_001',
          color: resolveColor(r.sourceId, undefined, r.sourceId, false),
        });
      }
      if (!map.has(r.targetId)) {
        map.set(r.targetId, {
          id: r.targetId,
          label: r.targetId,
          isSurface: r.targetId === 'workspace_surface_001',
          color: resolveColor(r.targetId, undefined, r.targetId, false),
        });
      }
    });
    return Array.from(map.values());
  }, [baseObjects, filteredRelations, colorMap]);

  return (
    <section className="inspector" aria-label="Inspector">
      <div className="inspector-bar">
        <div className="tabs" role="tablist" aria-label="Inspector sections">
          <button
            type="button"
            role="tab"
            id="inspector-tab-objects"
            aria-selected={activeTab === 'objects'}
            aria-controls="inspector-objects-panel"
            className="tab-btn"
            onClick={() => setActiveTab('objects')}
          >
            <span>Objects</span>
            <span className="tab-count">{baseObjects.length}</span>
          </button>

          <button
            type="button"
            role="tab"
            id="inspector-tab-relations"
            aria-selected={activeTab === 'relations'}
            aria-controls="inspector-relations-panel"
            className="tab-btn"
            onClick={() => setActiveTab('relations')}
          >
            <span>Relations</span>
            <span className="tab-count">{filteredRelations.length}</span>
          </button>

          {memory && (
            <button
              type="button"
              role="tab"
              id="inspector-tab-memory"
              aria-selected={activeTab === 'memory'}
              aria-controls="inspector-memory-panel"
              className="tab-btn"
              onClick={() => setActiveTab('memory')}
            >
              <span>Memory</span>
              <span className="tab-count">{memory.ledger.filter((l) => l.sggSkipped).length}↷</span>
            </button>
          )}
        </div>

        <div className="inspector-tools" style={activeTab === 'memory' ? { display: 'none' } : undefined}>
          {activeTab === 'relations' && (
            <div className="seg seg--compact" role="group" aria-label="Relation view">
              <button
                type="button"
                className="seg-btn"
                aria-pressed={relationView === 'list'}
                onClick={() => setRelationView('list')}
              >
                List
              </button>
              <button
                type="button"
                className="seg-btn"
                aria-pressed={relationView === 'graph'}
                onClick={() => setRelationView('graph')}
              >
                Graph
              </button>
            </div>
          )}

          {/* Multi-Frame Checkable Filter Dropdown */}
          <div className="inspector-filter-wrap" ref={filterRef}>
            <button
              type="button"
              className="wb-select wb-select--compact inspector-filter-btn"
              aria-haspopup="dialog"
              aria-expanded={isFilterOpen}
              aria-label="Filter inspector frames and predicates"
              onClick={() => setIsFilterOpen((v) => !v)}
            >
              <span className="inspector-filter-btn-text">{filterButtonLabel}</span>
            </button>

            {isFilterOpen && (
              <div className="inspector-filter-menu" role="dialog" aria-label="Inspector filter">
                {/* Frame Scope Mode */}
                <div className="inspector-filter-section">
                  <button
                    type="button"
                    className={`inspector-filter-opt ${scopeMode === 'this_frame' ? 'is-active' : ''}`}
                    onClick={() => {
                      setScopeMode('this_frame');
                      setIsFilterOpen(false);
                    }}
                  >
                    <span>
                      Current frame
                      {activeFrameData ? ` (Frame ${activeFrameData.frameIndex})` : ''}
                    </span>
                  </button>
                  <button
                    type="button"
                    className={`inspector-filter-opt ${scopeMode === 'all_selected' ? 'is-active' : ''}`}
                    onClick={() => {
                      handleSelectAllInspectorFrames();
                      setIsFilterOpen(false);
                    }}
                  >
                    <span>All selected frames ({orderedSelectedFrames.length})</span>
                  </button>
                </div>

                {/* Per-Frame Checkboxes for Selected Frames */}
                {orderedSelectedFrames.length > 0 && (
                  <div className="inspector-filter-section">
                    <div className="inspector-filter-frames-head">
                      <span className="inspector-filter-heading">Selected frames</span>
                      <div className="inspector-filter-quick">
                        <button
                          type="button"
                          className="btn-quiet"
                          onClick={handleSelectAllInspectorFrames}
                        >
                          All
                        </button>
                        <button
                          type="button"
                          className="btn-quiet"
                          onClick={handleDeselectAllInspectorFrames}
                        >
                          None
                        </button>
                      </div>
                    </div>

                    <div className="inspector-filter-check-list">
                      {orderedSelectedFrames.map((f) => {
                        const isChecked =
                          scopeMode === 'this_frame'
                            ? activeFrameData?.frameId === f.frameId
                            : !excludedFrameIds.has(f.frameId);
                        return (
                          <label
                            key={f.frameId}
                            className={`wb-check-label inspector-filter-check-row ${
                              isChecked ? 'is-checked' : ''
                            }`}
                          >
                            <input
                              type="checkbox"
                              className="wb-checkbox"
                              checked={isChecked}
                              onChange={() => handleToggleInspectorFrame(f.frameId)}
                            />
                            <span>Frame {f.frameIndex}</span>
                            <span className="inspector-filter-check-meta">
                              {f.objects.length} obj
                            </span>
                          </label>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* Predicate Filter (Relations tab) */}
                {activeTab === 'relations' && baseRelations.length > 0 && (
                  <div className="inspector-filter-section">
                    <div className="inspector-filter-frames-head">
                      <span className="inspector-filter-heading">Predicate</span>
                    </div>
                    <button
                      type="button"
                      className={`inspector-filter-opt ${predicateFilter === 'all' ? 'is-active' : ''}`}
                      onClick={() => {
                        setPredicateFilter('all');
                        setIsFilterOpen(false);
                      }}
                    >
                      All predicates ({baseRelations.length})
                    </button>
                    {CANONICAL_PREDICATES.map((p) => {
                      const count = baseRelations.filter((r) => r.predicate === p.canonical).length;
                      if (count === 0) return null;
                      return (
                        <button
                          key={p.canonical}
                          type="button"
                          className={`inspector-filter-opt ${
                            predicateFilter === p.canonical ? 'is-active' : ''
                          }`}
                          onClick={() => {
                            setPredicateFilter(p.canonical);
                            setIsFilterOpen(false);
                          }}
                        >
                          {p.canonical.replace(/_/g, ' ')} ({count})
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            )}
          </div>

          {onClosePane && (
            <button
              type="button"
              className="pane-close-btn"
              aria-label="Hide List panel"
              title="Hide Objects & Relations list"
              onClick={onClosePane}
            >
              <X size={13} />
            </button>
          )}
        </div>
      </div>

      {/* Objects Panel */}
      {activeTab === 'objects' && (
        <div
          id="inspector-objects-panel"
          role="tabpanel"
          aria-labelledby="inspector-tab-objects"
          className="inspector-body"
        >
          {baseObjects.length === 0 ? (
            <div className="inspector-empty">No objects detected in this frame.</div>
          ) : (
            <>
              {baseObjects.map((obj) => {
                const unmapped = isObjectUnmapped(obj);
                const instanceId = obj.instanceId || obj.detectionId;
                const isSurface = instanceId === 'workspace_surface_001';
                const color = resolveColor(
                  obj.detectionId,
                  obj.projectCategory || obj.modelLabel,
                  obj.instanceId,
                  unmapped
                );

                const isSelected =
                  checkMatch(selectedId, obj.detectionId) ||
                  (obj.instanceId ? checkMatch(selectedId, obj.instanceId) : false);

                const inst = obj.instanceId ? instanceMap.get(obj.instanceId) : undefined;
                const rawClassName = (obj.projectCategory || obj.modelLabel || '').replace(/_/g, ' ');
                const objFrameIdx = obj.frameId ? frameIndexMap.get(obj.frameId) : undefined;

                let noteText: string | null = null;
                let useMonoNote = false;
                if (unmapped) {
                  noteText = 'unmapped';
                } else if (inst?.status === 'moved') {
                  const firstIdx = frameIndexMap.get(inst.firstSeenFrameId);
                  noteText = firstIdx ? `moved since Frame ${firstIdx}` : 'moved';
                } else if (inst && inst.firstSeenFrameId !== inst.lastSeenFrameId) {
                  const firstIdx = frameIndexMap.get(inst.firstSeenFrameId);
                  const lastIdx = frameIndexMap.get(inst.lastSeenFrameId);
                  if (firstIdx && lastIdx && lastIdx > firstIdx) {
                    noteText = `seen in Frame ${firstIdx}–${lastIdx}`;
                  }
                } else if (obj.detectionId && obj.detectionId !== instanceId && !isSurface) {
                  noteText = obj.detectionId;
                  useMonoNote = true;
                }

                const frameTag = showFrameOrigin && objFrameIdx ? `Frame ${objFrameIdx}` : null;
                const pct = Math.round(obj.confidence * 100);

                return (
                  <button
                    key={`${obj.frameId || 'f'}_${obj.detectionId}`}
                    type="button"
                    className="obj-row"
                    aria-pressed={isSelected}
                    onMouseEnter={() => onHover(obj.detectionId)}
                    onMouseLeave={() => onHover(null)}
                    onClick={() => onSelect(isSelected ? null : obj.detectionId)}
                  >
                    <span className="swatch swatch--bar" style={{ backgroundColor: color }} aria-hidden="true" />
                    <span className="obj-main">
                      <span className="obj-id">
                        {instanceId}
                        {obj.memoryStatus === 'held' && (
                          <span className="mem-tag mem-c-reuse" title="Detector missed it, but its area did not change: memory keeps it">held</span>
                        )}
                        {obj.memoryStatus === 'updated' && (
                          <span className="mem-tag mem-c-selective" title="Its area changed: re-detected and updated">updated</span>
                        )}
                        {obj.memoryStatus === 'new' && (
                          <span className="mem-tag mem-c-full" title="First seen in this frame">new</span>
                        )}
                      </span>
                      <span className="obj-sub">
                        {rawClassName}
                        {noteText ? (
                          <>
                            {', '}
                            <span className={useMonoNote ? 'mono' : undefined}>{noteText}</span>
                          </>
                        ) : null}
                        {frameTag ? `, ${frameTag}` : ''}
                      </span>
                    </span>

                    <span className="obj-conf-col">
                      {isSurface ? (
                        <span className="obj-derived-label">derived</span>
                      ) : (
                        <>
                          <span className="obj-conf-track" aria-hidden="true">
                            <span className="obj-conf-fill" style={{ width: `${Math.min(100, Math.max(0, pct))}%` }} />
                          </span>
                          <span className="obj-conf-num">{pct}%</span>
                        </>
                      )}
                    </span>
                  </button>
                );
              })}

              <div className="inspector-foot-note">
                Confidence is the detector&rsquo;s score for this frame.
              </div>
            </>
          )}
        </div>
      )}

      {/* Memory Panel */}
      {activeTab === 'memory' && memory && (
        <div id="inspector-memory-panel" role="tabpanel" aria-labelledby="inspector-tab-memory" className="inspector-body">
          <MemoryPanel {...memory} frames={allFrames} activeFrameId={activeFrameData?.frameId || null} />
        </div>
      )}

      {/* Relations Panel */}
      {activeTab === 'relations' && (
        <div
          id="inspector-relations-panel"
          role="tabpanel"
          aria-labelledby="inspector-tab-relations"
          className="inspector-body"
        >
          {filteredRelations.length === 0 ? (
            <div className="inspector-empty">No relations found between the objects in this frame.</div>
          ) : relationView === 'list' ? (
            <>
              {filteredRelations.map((rel, idx) => {
                const subjColor = resolveColor(
                  rel.sourceId,
                  'subjectObj' in rel ? rel.subjectObj?.projectCategory || rel.subjectObj?.modelLabel : undefined,
                  rel.sourceId,
                  'subjectObj' in rel && rel.subjectObj ? isObjectUnmapped(rel.subjectObj) : false
                );
                const objColor = resolveColor(
                  rel.targetId,
                  'targetObj' in rel ? rel.targetObj?.projectCategory || rel.targetObj?.modelLabel : undefined,
                  rel.targetId,
                  'targetObj' in rel && rel.targetObj ? isObjectUnmapped(rel.targetObj) : false
                );

                const isActive =
                  checkMatch(selectedId, rel.sourceId) || checkMatch(hoveredId, rel.sourceId);

                const predicateLabel = formatPredicateText(rel.predicate);
                const frameIdx = rel.frameId ? frameIndexMap.get(rel.frameId) : undefined;
                const fullTriplet = `${rel.sourceId} ${predicateLabel} ${rel.targetId}`;

                return (
                  <button
                    key={`${rel.frameId || 'f'}_${rel.id}_${idx}`}
                    type="button"
                    className={`rel-row ${isActive ? 'is-active' : ''}`}
                    title={fullTriplet}
                    onMouseEnter={() => onHover(rel.sourceId)}
                    onMouseLeave={() => onHover(null)}
                    onClick={() => onSelect(checkMatch(selectedId, rel.sourceId) ? null : rel.sourceId)}
                  >
                    <span className="rel-triplet-grid">
                      <span className="rel-entity">
                        <span className="swatch" style={{ backgroundColor: subjColor }} aria-hidden="true" />
                        <span className="rel-entity-id">{rel.sourceId}</span>
                      </span>
                      <span className="rel-predicate">
                        {predicateLabel}
                        {'memoryStatus' in rel && rel.memoryStatus === 'preserved' && (
                          <span className="mem-tag mem-c-reuse" title="Kept from memory: neither object changed">mem</span>
                        )}
                        {'memoryStatus' in rel && rel.memoryStatus === 'added' && (
                          <span className="mem-tag mem-c-full" title="New relation in a changed area">new</span>
                        )}
                      </span>
                      <span className="rel-entity">
                        <span className="swatch" style={{ backgroundColor: objColor }} aria-hidden="true" />
                        <span className="rel-entity-id">{rel.targetId}</span>
                      </span>
                      <span className="rel-score">{Math.round(rel.confidence * 100)}%</span>
                    </span>

                    {showFrameOrigin && frameIdx !== undefined && (
                      <span className="rel-frame-note">Frame {frameIdx}</span>
                    )}
                  </button>
                );
              })}

              {lowRelationScores && (
                <div className="inspector-foot-note">
                  Relation scores are low on this frame; answers that rely on them say so.
                </div>
              )}
            </>
          ) : (
            <div className="graph-view-box">
              <svg width="100%" viewBox="0 0 420 220" aria-label="Scene graph network diagram">
                {filteredRelations.slice(0, 16).map((edge, idx) => {
                  const total = Math.min(graphNodes.length, 12) || 1;
                  const sIdx = graphNodes.findIndex((n) => n.id === edge.sourceId);
                  const tIdx = graphNodes.findIndex((n) => n.id === edge.targetId);
                  if (sIdx < 0 || tIdx < 0 || sIdx >= 12 || tIdx >= 12) return null;

                  const getCoord = (index: number, isSurface: boolean) => {
                    if (isSurface) return { x: 210, y: 110 };
                    const angle = (index / total) * 2 * Math.PI;
                    return { x: 210 + 138 * Math.cos(angle), y: 110 + 72 * Math.sin(angle) };
                  };

                  const p1 = getCoord(sIdx, graphNodes[sIdx].isSurface);
                  const p2 = getCoord(tIdx, graphNodes[tIdx].isSurface);
                  const touched = checkMatch(selectedId || hoveredId, edge.sourceId);

                  return (
                    <g key={`${edge.id}_${idx}`}>
                      <line
                        x1={p1.x}
                        y1={p1.y}
                        x2={p2.x}
                        y2={p2.y}
                        stroke={touched ? graphNodes[sIdx].color : 'var(--ink-2)'}
                        strokeWidth={touched ? 1.5 : 1.1}
                        strokeOpacity={touched ? 0.95 : 0.45}
                      />
                      <text
                        x={(p1.x + p2.x) / 2}
                        y={(p1.y + p2.y) / 2 - 3}
                        fill="var(--ink-3)"
                        fontSize="8.5"
                        fontFamily="var(--sans)"
                        textAnchor="middle"
                      >
                        {formatPredicateText(edge.predicate)}
                      </text>
                    </g>
                  );
                })}

                {graphNodes.slice(0, 12).map((node, idx) => {
                  const total = Math.min(graphNodes.length, 12) || 1;
                  const cx = node.isSurface ? 210 : 210 + 138 * Math.cos((idx / total) * 2 * Math.PI);
                  const cy = node.isSurface ? 110 : 110 + 72 * Math.sin((idx / total) * 2 * Math.PI);
                  const active = checkMatch(selectedId || hoveredId, node.id);

                  return (
                    <g
                      key={node.id}
                      style={{ cursor: 'pointer' }}
                      onMouseEnter={() => onHover(node.id)}
                      onMouseLeave={() => onHover(null)}
                      onClick={() => onSelect(checkMatch(selectedId, node.id) ? null : node.id)}
                    >
                      <circle
                        cx={cx}
                        cy={cy}
                        r={node.isSurface ? 18 : 13}
                        fill="var(--pane)"
                        stroke={active ? 'var(--ink)' : node.color}
                        strokeWidth={active ? 2 : 1.5}
                      />
                      <text
                        x={cx}
                        y={cy + 3}
                        fill="var(--ink)"
                        fontSize="8.5"
                        fontFamily="var(--mono)"
                        textAnchor="middle"
                      >
                        {node.id.slice(0, 8)}
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>
          )}
        </div>
      )}
    </section>
  );
};
