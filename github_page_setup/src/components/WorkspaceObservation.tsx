/**
 * WorkspaceObservation (Center Viewer) Component.
 * Houses viewer head with overlay controls & prominence slider,
 * image canvas on --well (single frame or multi-frame grid), and bottom Focus strip.
 */

import React, { useState, useEffect, useRef } from 'react';
import { X } from 'lucide-react';
import { BoundingBoxOverlay, OverlayMode } from './BoundingBoxOverlay';
import { SGGObjectDetection, SGGRelation } from '../models/sgg/SGGEngine';
import { formatHumanTime } from '../utils/time';
import { getCategoryColor, isObjectUnmapped } from '../utils/colors';
import { MemoryLedgerRecord } from '../memory/memoryTypes';

export interface FrameObservationData {
  frameId: string;
  frameIndex: number;
  timestamp: string;
  imageSrc: string;
  imgWidth: number;
  imgHeight: number;
  objects: SGGObjectDetection[];
  relationships: SGGRelation[];
}

interface WorkspaceObservationProps {
  activeFrameData: FrameObservationData | null;
  selectedFramesData: FrameObservationData[];
  activeFrameId: string | null;
  onActivateFrame: (frameId: string) => void;
  hasFrames: boolean;

  // Fallback props if needed before frame hydration
  imageSrc: string | null;
  imgWidth: number;
  imgHeight: number;
  objects: SGGObjectDetection[];
  relationships: SGGRelation[];

  // Interactive highlighting
  hoveredId: string | null;
  onHover: (id: string | null) => void;
  selectedId: string | null;
  onSelect: (id: string | null) => void;
  colorMap?: Map<string, string>;
  isEntityMatch?: (id1: string | null | undefined, id2: string | null | undefined) => boolean;

  // Empty state actions
  onUploadImages: (files: FileList | File[]) => void;
  onImageSelected: (file: File | Blob, filename: string) => void;
  onSelectAllFrames?: () => void;
  onClosePane?: () => void;

  // Selective Scene-Graph Memory
  memoryByFrame?: Map<string, MemoryLedgerRecord>;
  showChangeOverlay?: boolean;
  onRunDemo?: () => void;
}

const MODE_BADGE: Record<MemoryLedgerRecord['mode'], string> = {
  full: 'Full rebuild',
  selective: 'Selective update',
  reuse: 'Reused from memory',
};

/** Grid of the cells the change detector flagged, drawn over the photo. */
const ChangeOverlay: React.FC<{ ledger: MemoryLedgerRecord | undefined; show: boolean; compact?: boolean }> = ({ ledger, show, compact }) => {
  if (!ledger) return null;
  const pct = ledger.change ? `${(ledger.change.rawChangedRatio * 100).toFixed(1)}% changed` : 'first photo';
  return (
    <>
      <span className={`change-overlay-badge mem-bg-${ledger.mode}`}>
        {compact ? MODE_BADGE[ledger.mode].split(' ')[0] : `${MODE_BADGE[ledger.mode]} · ${pct}`}
      </span>
      {show && ledger.change && (
        <div
          className="change-overlay"
          aria-hidden="true"
          style={{
            gridTemplateColumns: `repeat(${ledger.change.cols}, 1fr)`,
            gridTemplateRows: `repeat(${ledger.change.rows}, 1fr)`,
          }}
        >
          {ledger.change.cells.map((c, i) => (
            <span key={i} className={c ? undefined : 'is-off'} />
          ))}
        </div>
      )}
    </>
  );
};

function formatFrameNumberList(frames: FrameObservationData[]): string {
  const nums = frames.map((f) => f.frameIndex);
  if (nums.length === 0) return '';
  if (nums.length === 1) return `Frame ${nums[0]}`;
  if (nums.length === 2) return `Frames ${nums[0]} and ${nums[1]}`;
  return `Frames ${nums.slice(0, -1).join(', ')} and ${nums[nums.length - 1]}`;
}

export const WorkspaceObservation: React.FC<WorkspaceObservationProps> = ({
  activeFrameData,
  selectedFramesData,
  activeFrameId,
  onActivateFrame,
  hasFrames,
  imageSrc,
  imgWidth,
  imgHeight,
  objects,
  relationships,
  hoveredId,
  onHover,
  selectedId,
  onSelect,
  colorMap,
  isEntityMatch,
  onUploadImages,
  onImageSelected,
  onSelectAllFrames,
  onClosePane,
  memoryByFrame,
  showChangeOverlay = false,
  onRunDemo,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [mode, setMode] = useState<OverlayMode>('focus');
  const [annotationOpacity, setAnnotationOpacity] = useState<number>(100);

  // Escape key clears focused object
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onSelect(null);
        onHover(null);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [onSelect, onHover]);

  const loadSampleImage = async () => {
    try {
      const baseUrl = (typeof import.meta !== 'undefined' && (import.meta as { env?: { BASE_URL?: string } }).env?.BASE_URL) || '/';
      const res = await fetch(`${baseUrl}samples/sample_workspace_1.jpg`);
      const blob = await res.blob();
      onImageSelected(blob, 'sample_workspace_1.jpg');
    } catch (err) {
      console.error('Failed to load sample image:', err);
    }
  };

  const isMultiFrame = selectedFramesData.length > 1;
  const viewFrame = !isMultiFrame ? activeFrameData || selectedFramesData[0] || null : null;

  // Visible detections & relationships in viewer for focus strip lookup
  const visibleObjects = isMultiFrame
    ? selectedFramesData.flatMap((f) => f.objects)
    : viewFrame
    ? viewFrame.objects
    : [];

  const visibleRelationships = isMultiFrame
    ? selectedFramesData.flatMap((f) => f.relationships)
    : viewFrame
    ? viewFrame.relationships
    : [];

  const selectedObj = selectedId
    ? visibleObjects.find((o) => {
        if (isEntityMatch) {
          return isEntityMatch(selectedId, o.detectionId) || isEntityMatch(selectedId, o.instanceId);
        }
        return o.detectionId === selectedId || o.instanceId === selectedId;
      }) || null
    : null;

  const selectedColor = selectedObj
    ? colorMap?.get(selectedObj.detectionId) ||
      (selectedObj.instanceId ? colorMap?.get(selectedObj.instanceId) : undefined) ||
      getCategoryColor(selectedObj.projectCategory || selectedObj.modelLabel, selectedObj.instanceId, !isObjectUnmapped(selectedObj))
    : 'var(--ink-3)';

  const selectedConnectedRels = selectedObj
    ? visibleRelationships.filter((r) => {
        if (isEntityMatch) {
          return (
            isEntityMatch(selectedObj.detectionId, r.subjectDetectionId) ||
            isEntityMatch(selectedObj.instanceId, r.subjectDetectionId) ||
            isEntityMatch(selectedObj.detectionId, r.objectDetectionId) ||
            isEntityMatch(selectedObj.instanceId, r.objectDetectionId)
          );
        }
        return (
          r.subjectDetectionId === selectedObj.detectionId ||
          r.objectDetectionId === selectedObj.detectionId ||
          (selectedObj.instanceId &&
            (r.subjectDetectionId === selectedObj.instanceId ||
              r.objectDetectionId === selectedObj.instanceId))
        );
      })
    : [];

  const focusClassName = selectedObj
    ? (selectedObj.projectCategory || selectedObj.modelLabel || '').replace(/_/g, ' ')
    : '—';

  const focusConfidence = selectedObj
    ? selectedObj.instanceId === 'workspace_surface_001'
      ? 'derived'
      : `${Math.round(selectedObj.confidence * 100)}%`
    : '—';

  const focusBoxText = selectedObj
    ? `${selectedObj.bbox[0].toFixed(1)}, ${selectedObj.bbox[1].toFixed(1)} to ${selectedObj.bbox[2].toFixed(1)}, ${selectedObj.bbox[3].toFixed(1)}`
    : '—';

  const renderViewerTitle = () => {
    if (!hasFrames && !imageSrc) {
      return <h1 className="viewer-title">Workspace viewer</h1>;
    }
    if (isMultiFrame) {
      const totalObj = selectedFramesData.reduce((acc, f) => acc + f.objects.length, 0);
      const totalRel = selectedFramesData.reduce((acc, f) => acc + f.relationships.length, 0);
      return (
        <div className="viewer-title-group">
          <h1 className="viewer-title">Comparing {selectedFramesData.length} frames</h1>
          <span className="viewer-meta-part">{formatFrameNumberList(selectedFramesData)}</span>
          <span className="viewer-meta-part viewer-meta-part--divided">
            {totalObj} object{totalObj === 1 ? '' : 's'}, {totalRel} relation{totalRel === 1 ? '' : 's'}
          </span>
        </div>
      );
    }
    if (viewFrame) {
      return (
        <div className="viewer-title-group">
          <h1 className="viewer-title">Frame {viewFrame.frameIndex}</h1>
          <span className="viewer-meta-part">
            Captured {formatHumanTime(viewFrame.timestamp)}, {viewFrame.imgWidth} &times; {viewFrame.imgHeight} px
          </span>
          <span className="viewer-meta-part viewer-meta-part--divided">
            {viewFrame.objects.length} object{viewFrame.objects.length === 1 ? '' : 's'},{' '}
            {viewFrame.relationships.length} relation{viewFrame.relationships.length === 1 ? '' : 's'}
          </span>
        </div>
      );
    }
    return <h1 className="viewer-title">Workspace viewer</h1>;
  };

  return (
    <section className="viewer" aria-label="Image viewer">
      <input
        ref={fileInputRef}
        type="file"
        multiple
        accept="image/png,image/jpeg,image/webp"
        className="hidden-input"
        onChange={(e) => {
          if (e.target.files && e.target.files.length > 0) {
            onUploadImages(e.target.files);
            e.target.value = '';
          }
        }}
      />

      {/* Viewer Head */}
      <div className="viewer-head">
        {renderViewerTitle()}

        <div className="viewer-controls">
          <div className="seg" role="group" aria-label="Overlay mode">
            <button
              type="button"
              className="seg-btn"
              aria-pressed={mode === 'focus'}
              onClick={() => setMode('focus')}
            >
              Focus
            </button>
            <button
              type="button"
              className="seg-btn"
              aria-pressed={mode === 'objects'}
              onClick={() => setMode('objects')}
            >
              Objects
            </button>
            <button
              type="button"
              className="seg-btn"
              aria-pressed={mode === 'relationships'}
              onClick={() => setMode('relationships')}
            >
              Relations
            </button>
            <button
              type="button"
              className="seg-btn"
              aria-pressed={mode === 'clean'}
              onClick={() => setMode('clean')}
            >
              Photo only
            </button>
          </div>

          <div className="overlay-slider">
            <label htmlFor="overlay-prominence-range" className="overlay-slider-label">
              Overlay
            </label>
            <input
              id="overlay-prominence-range"
              type="range"
              min={0}
              max={100}
              value={annotationOpacity}
              onChange={(e) => setAnnotationOpacity(Number(e.target.value))}
              className="overlay-slider-input"
            />
            <output htmlFor="overlay-prominence-range" className="overlay-slider-value">
              {annotationOpacity}%
            </output>
          </div>

          {onClosePane && (
            <button
              type="button"
              className="pane-close-btn"
              aria-label="Hide Frame viewer"
              title="Hide Frame viewer"
              onClick={onClosePane}
            >
              <X size={13} />
            </button>
          )}
        </div>
      </div>

      {/* Canvas Well */}
      <div className="viewer-canvas">
        {!hasFrames && !imageSrc ? (
          <div className="viewer-empty-msg">
            <p className="rail-dropzone-title">Add your first frame</p>
            <p className="rail-dropzone-sub" style={{ marginTop: 4 }}>
              Drop workspace photos here, or click to browse. Each photo becomes a frame in this sequence.
            </p>
            <div style={{ display: 'flex', justifyContent: 'center', gap: 8, marginTop: 14 }}>
              <button
                type="button"
                className="btn"
                onClick={() => fileInputRef.current?.click()}
              >
                Upload images
              </button>
              {onRunDemo && (
                <button type="button" className="btn-primary" onClick={onRunDemo}>
                  Play desk demo
                </button>
              )}
              <button
                type="button"
                className="btn-quiet"
                onClick={loadSampleImage}
              >
                Load sample photo
              </button>
            </div>
          </div>
        ) : isMultiFrame ? (
          <div
            className={`multi-frame-grid ${
              selectedFramesData.length === 2
                ? 'grid-2-col'
                : selectedFramesData.length <= 4
                ? 'grid-4-col'
                : 'grid-scroll-col'
            }`}
          >
            {selectedFramesData.map((fData) => {
              const isTileActive = fData.frameId === activeFrameId;
              return (
                <div
                  key={fData.frameId}
                  className={`multi-frame-tile ${isTileActive ? 'is-active' : ''}`}
                  onClick={() => onActivateFrame(fData.frameId)}
                >
                  <div className="multi-frame-tile-media">
                    <div
                      className="viewer-media-frame"
                      style={
                        fData.imgWidth > 0 && fData.imgHeight > 0
                          ? ({
                              aspectRatio: `${fData.imgWidth} / ${fData.imgHeight}`,
                              '--img-ratio': String(fData.imgWidth / fData.imgHeight),
                            } as React.CSSProperties)
                          : undefined
                      }
                    >
                      <img
                        src={fData.imageSrc}
                        alt={`Frame ${fData.frameIndex}`}
                        className="viewer-img"
                      />
                      <ChangeOverlay ledger={memoryByFrame?.get(fData.frameId)} show={showChangeOverlay} compact />
                      <BoundingBoxOverlay
                        objects={fData.objects}
                        relationships={fData.relationships}
                        imgWidth={fData.imgWidth}
                        imgHeight={fData.imgHeight}
                        mode={mode}
                        masterOpacity={annotationOpacity / 100}
                        hoveredId={hoveredId}
                        onHover={onHover}
                        selectedId={selectedId}
                        onSelect={onSelect}
                        colorMap={colorMap}
                        isEntityMatch={isEntityMatch}
                      />
                    </div>
                  </div>
                  <div className="multi-frame-caption">
                    <span className="multi-frame-name">Frame {fData.frameIndex}</span>
                    <span className="multi-frame-time">{formatHumanTime(fData.timestamp)}</span>
                  </div>
                </div>
              );
            })}
          </div>
        ) : viewFrame ? (
          <div className="viewer-stage">
            <div
              className="viewer-media-frame"
              style={
                viewFrame.imgWidth > 0 && viewFrame.imgHeight > 0
                  ? ({
                      aspectRatio: `${viewFrame.imgWidth} / ${viewFrame.imgHeight}`,
                      '--img-ratio': String(viewFrame.imgWidth / viewFrame.imgHeight),
                    } as React.CSSProperties)
                  : undefined
              }
            >
              <img
                src={viewFrame.imageSrc || imageSrc || ''}
                alt={`Frame ${viewFrame.frameIndex}`}
                className="viewer-img"
              />
              <ChangeOverlay ledger={memoryByFrame?.get(viewFrame.frameId)} show={showChangeOverlay} />
              <BoundingBoxOverlay
                objects={viewFrame.objects}
                relationships={viewFrame.relationships}
                imgWidth={viewFrame.imgWidth || imgWidth}
                imgHeight={viewFrame.imgHeight || imgHeight}
                mode={mode}
                masterOpacity={annotationOpacity / 100}
                hoveredId={hoveredId}
                onHover={onHover}
                selectedId={selectedId}
                onSelect={onSelect}
                colorMap={colorMap}
                isEntityMatch={isEntityMatch}
              />
            </div>
          </div>
        ) : (
          <div className="viewer-empty-msg">
            <p className="rail-dropzone-title">No frames selected</p>
            <p className="rail-dropzone-sub" style={{ marginTop: 4 }}>
              Tick Use for answers on one or more frames in Sequence, or click a frame thumbnail to inspect it.
            </p>
            {onSelectAllFrames && (
              <div style={{ display: 'flex', justifyContent: 'center', marginTop: 14 }}>
                <button
                  type="button"
                  className="btn"
                  onClick={onSelectAllFrames}
                >
                  Use all frames
                </button>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Fixed-Height Bottom Focus Strip */}
      <div className="focus-strip" aria-live="polite">
        <div className="focus-fields">
          <div className="focus-field">
            <span className="focus-field-label">Focused object</span>
            <span className="focus-field-value">
              <span className="swatch" style={{ backgroundColor: selectedColor }} aria-hidden="true" />
              <span className={selectedObj ? 'mono' : undefined}>
                {selectedObj ? selectedObj.instanceId || selectedObj.detectionId : 'None'}
              </span>
            </span>
          </div>

          <div className="focus-field">
            <span className="focus-field-label">Class</span>
            <span className="focus-field-value">{focusClassName}</span>
          </div>

          <div className="focus-field">
            <span className="focus-field-label">Confidence</span>
            <span className="focus-field-value">{focusConfidence}</span>
          </div>

          <div className="focus-field">
            <span className="focus-field-label">Box (x1, y1 to x2, y2)</span>
            <span className="focus-field-value">{focusBoxText}</span>
          </div>

          <div className="focus-field">
            <span className="focus-field-label">Relations</span>
            <span className="focus-field-value">
              {selectedObj ? selectedConnectedRels.length : '—'}
            </span>
          </div>
        </div>

        <div className="focus-clear-wrap">
          <button
            type="button"
            className="btn-quiet"
            disabled={!selectedObj && !hoveredId}
            onClick={() => {
              onSelect(null);
              onHover(null);
            }}
          >
            <span>Clear focus</span>
            <kbd className="kbd-hint">Esc</kbd>
          </button>
        </div>
      </div>
    </section>
  );
};
