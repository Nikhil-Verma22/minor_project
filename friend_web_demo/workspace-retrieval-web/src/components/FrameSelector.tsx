/**
 * FrameSelector (Sequence Rail) Component.
 * Unified chronological observation sequence combining timeline selection,
 * active frame viewing, elapsed time gaps, and history actions (Export / Delete all).
 */

import React, { useEffect, useRef, useState } from 'react';
import { MoreHorizontal, Trash2, X } from 'lucide-react';
import { formatHumanTime } from '../utils/time';
import { ExportImportService } from '../memory/exportImport';

export interface FrameItem {
  frameId: string;
  frameIndex: number;
  timestamp: string;
  imageWidth: number;
  imageHeight: number;
  thumbnailDataUrl?: string;
  imageSrc?: string;
  status?: 'pending' | 'processing' | 'completed' | 'failed';
  objectCount?: number;
  relationCount?: number;
}

export interface FrameSelectorProps {
  frames: FrameItem[];
  activeFrameId: string | null;
  selectedFrameIds: string[];
  onActivateFrame: (frameId: string) => void;
  onToggleFrameSelect: (frameId: string) => void;
  onSelectAll: () => void;
  onClearSelection: () => void;
  onUploadImages: (files: FileList | File[]) => void;
  onDeleteFrame?: (frameId: string) => void;
  onClearMemory?: () => void;
  onRetryFrame?: (frame: FrameItem) => void;
  onClosePane?: () => void;
  isProcessing?: boolean;
}

function formatElapsedGap(prevIso: string, nextIso: string): string {
  const t1 = Date.parse(prevIso);
  const t2 = Date.parse(nextIso);
  if (!Number.isFinite(t1) || !Number.isFinite(t2)) {
    return 'later';
  }
  const diffSec = Math.max(0, Math.round((t2 - t1) / 1000));
  if (diffSec < 60) {
    return `${diffSec} s later`;
  }
  const totalMin = Math.floor(diffSec / 60);
  const remSec = diffSec % 60;
  if (totalMin < 60) {
    return remSec > 0 ? `${totalMin} min ${remSec} s later` : `${totalMin} min later`;
  }
  const hours = Math.floor(totalMin / 60);
  const remMin = totalMin % 60;
  return remMin > 0 ? `${hours} h ${remMin} min later` : `${hours} h later`;
}

export const FrameSelector: React.FC<FrameSelectorProps> = ({
  frames,
  activeFrameId,
  selectedFrameIds,
  onActivateFrame,
  onToggleFrameSelect,
  onSelectAll,
  onClearSelection,
  onUploadImages,
  onDeleteFrame,
  onClearMemory,
  onRetryFrame,
  onClosePane,
  isProcessing = false,
}) => {
  const uploadInputRef = useRef<HTMLInputElement>(null);
  const moreRef = useRef<HTMLDivElement>(null);
  const [frameToDelete, setFrameToDelete] = useState<FrameItem | null>(null);
  const [confirmClearAll, setConfirmClearAll] = useState(false);
  const [isMoreOpen, setIsMoreOpen] = useState(false);

  // Oldest at top, newest at bottom
  const sortedFrames = [...frames].sort((a, b) => a.frameIndex - b.frameIndex);

  useEffect(() => {
    if (!isMoreOpen) return;
    const handleOutside = (e: MouseEvent) => {
      if (moreRef.current && !moreRef.current.contains(e.target as Node)) {
        setIsMoreOpen(false);
      }
    };
    const handleEsc = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setIsMoreOpen(false);
    };
    document.addEventListener('mousedown', handleOutside);
    document.addEventListener('keydown', handleEsc);
    return () => {
      document.removeEventListener('mousedown', handleOutside);
      document.removeEventListener('keydown', handleEsc);
    };
  }, [isMoreOpen]);

  const handleUploadChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      onUploadImages(e.target.files);
      e.target.value = '';
    }
  };

  const handleExportHistory = async () => {
    setIsMoreOpen(false);
    try {
      const json = await ExportImportService.exportAllToJson();
      ExportImportService.downloadJson(json, `workspace-memory-${Date.now()}.json`);
    } catch (err) {
      console.error('Failed to export memory:', err);
    }
  };

  const totalCount = sortedFrames.length;
  const selectedCount = selectedFrameIds.filter((id) =>
    sortedFrames.some((f) => f.frameId === id)
  ).length;

  return (
    <aside className="rail" aria-label="Sequence">
      <input
        ref={uploadInputRef}
        type="file"
        multiple
        accept="image/png,image/jpeg,image/webp"
        className="hidden-input"
        onChange={handleUploadChange}
      />

      {/* Delete Frame Confirmation Modal */}
      {frameToDelete && (
        <div
          className="wb-modal-backdrop"
          onClick={() => setFrameToDelete(null)}
        >
          <div
            className="wb-modal-card"
            role="dialog"
            aria-modal="true"
            aria-labelledby="delete-frame-title"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="wb-modal-head">
              <h4 id="delete-frame-title" className="wb-modal-title">
                Delete Frame {frameToDelete.frameIndex}?
              </h4>
              <button
                type="button"
                className="btn-quiet"
                aria-label="Close dialog"
                onClick={() => setFrameToDelete(null)}
              >
                <X size={14} />
              </button>
            </div>
            <div className="wb-modal-body">
              <p>
                This removes Frame {frameToDelete.frameIndex}, its stored image, and its frame-specific
                annotations. Other frames in this workspace stay intact.
              </p>
            </div>
            <div className="wb-modal-foot">
              <button
                type="button"
                className="btn"
                onClick={() => setFrameToDelete(null)}
              >
                Cancel
              </button>
              <button
                type="button"
                className="btn-primary"
                onClick={() => {
                  const id = frameToDelete.frameId;
                  setFrameToDelete(null);
                  onDeleteFrame?.(id);
                }}
              >
                Delete frame
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Delete All Frames Confirmation Modal */}
      {confirmClearAll && (
        <div
          className="wb-modal-backdrop"
          onClick={() => setConfirmClearAll(false)}
        >
          <div
            className="wb-modal-card"
            role="dialog"
            aria-modal="true"
            aria-labelledby="delete-all-title"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="wb-modal-head">
              <h4 id="delete-all-title" className="wb-modal-title">
                Delete all frames?
              </h4>
              <button
                type="button"
                className="btn-quiet"
                aria-label="Close dialog"
                onClick={() => setConfirmClearAll(false)}
              >
                <X size={14} />
              </button>
            </div>
            <div className="wb-modal-body">
              <p>
                This removes every observation frame, detected object instance, and stored scene graph
                from local browser memory.
              </p>
            </div>
            <div className="wb-modal-foot">
              <button
                type="button"
                className="btn"
                onClick={() => setConfirmClearAll(false)}
              >
                Cancel
              </button>
              <button
                type="button"
                className="btn-primary"
                onClick={() => {
                  setConfirmClearAll(false);
                  onClearMemory?.();
                }}
              >
                Delete all frames
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Rail Header */}
      <div className="rail-head">
        <div className="rail-title-row">
          <div className="rail-title">Sequence</div>
          {onClosePane && (
            <button
              type="button"
              className="pane-close-btn"
              aria-label="Hide Sequence panel"
              title="Hide Sequence"
              onClick={onClosePane}
            >
              <X size={13} />
            </button>
          )}
        </div>
        <div className="rail-meta">
          {totalCount} frame{totalCount === 1 ? '' : 's'}, {selectedCount} used for answers
        </div>

        {totalCount > 0 && (
          <div className="rail-actions">
            <button
              type="button"
              className="btn-quiet"
              onClick={onSelectAll}
              disabled={selectedCount === totalCount}
            >
              Use all frames
            </button>
            <button
              type="button"
              className="btn-quiet"
              onClick={onClearSelection}
              disabled={selectedCount === 0}
            >
              Clear
            </button>

            <div className="rail-more-wrap" ref={moreRef}>
              <button
                type="button"
                className="btn-quiet"
                aria-label="More"
                aria-expanded={isMoreOpen}
                aria-haspopup="menu"
                onClick={() => setIsMoreOpen((v) => !v)}
              >
                <MoreHorizontal size={14} />
              </button>

              {isMoreOpen && (
                <div className="rail-overflow-menu" role="menu">
                  <button
                    type="button"
                    role="menuitem"
                    className="rail-overflow-item"
                    onClick={handleExportHistory}
                    disabled={totalCount === 0}
                  >
                    Export history
                  </button>
                  <button
                    type="button"
                    role="menuitem"
                    className="rail-overflow-item rail-overflow-item--danger"
                    onClick={() => {
                      setIsMoreOpen(false);
                      setConfirmClearAll(true);
                    }}
                    disabled={totalCount === 0 || !onClearMemory}
                  >
                    Delete all frames
                  </button>
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Empty State or Sequence List */}
      {totalCount === 0 ? (
        <div className="rail-list-empty">
          <button
            type="button"
            className="rail-dropzone rail-dropzone--expanded"
            onClick={() => uploadInputRef.current?.click()}
            disabled={isProcessing}
          >
            <span className="rail-dropzone-title">Add your first frame</span>
            <span className="rail-dropzone-sub">
              Drop workspace photos here, or click to browse. Each photo becomes a frame in this sequence.
            </span>
          </button>
        </div>
      ) : (
        <>
          <div className="rail-list">
            {sortedFrames.map((frame, index) => {
              const isActive = frame.frameId === activeFrameId;
              const isSelected = selectedFrameIds.includes(frame.frameId);
              const status = frame.status || 'completed';
              const isFrameProcessing = status === 'processing' || status === 'pending';
              const prevFrame = index > 0 ? sortedFrames[index - 1] : null;

              return (
                <React.Fragment key={frame.frameId}>
                  {prevFrame && (
                    <div className="frame-gap" aria-hidden="true">
                      <div className="frame-gap-line-col">
                        <span className="frame-gap-line" />
                      </div>
                      <span className="frame-gap-label">
                        {formatElapsedGap(prevFrame.timestamp, frame.timestamp)}
                      </span>
                    </div>
                  )}

                  <div
                    className={`frame-row ${isActive ? 'is-active' : ''}`}
                    aria-current={isActive ? 'true' : undefined}
                    onClick={() => onToggleFrameSelect(frame.frameId)}
                  >
                    <div className="frame-thumb-col">
                      <button
                        type="button"
                        className="frame-thumb-btn"
                        aria-label={`${isSelected ? 'Deselect' : 'Select'} frame ${frame.frameIndex}`}
                        aria-pressed={isSelected}
                        onClick={(e) => {
                          e.stopPropagation();
                          onToggleFrameSelect(frame.frameId);
                        }}
                      >
                        {frame.thumbnailDataUrl || frame.imageSrc ? (
                          <img
                            src={frame.thumbnailDataUrl || frame.imageSrc}
                            alt={`Frame ${frame.frameIndex}`}
                            className="frame-thumb-img"
                          />
                        ) : (
                          <span className="frame-thumb-placeholder">No image</span>
                        )}
                      </button>

                      {isFrameProcessing && (
                        <div className="frame-progress-track" aria-hidden="true">
                          <div className="frame-progress-bar" />
                        </div>
                      )}
                    </div>

                    <div className="frame-text-col">
                      <button
                        type="button"
                        className="frame-name-btn"
                        aria-pressed={isSelected}
                        onClick={(e) => {
                          e.stopPropagation();
                          onToggleFrameSelect(frame.frameId);
                        }}
                      >
                        Frame {frame.frameIndex}
                      </button>
                      <span className="frame-time">{formatHumanTime(frame.timestamp)}</span>

                      {isFrameProcessing ? (
                        <span className="frame-status-processing">Detecting objects…</span>
                      ) : status === 'failed' ? (
                        <div className="frame-status-failed">
                          <span>Detection failed</span>
                          {onRetryFrame && (
                            <button
                              type="button"
                              className="btn-quiet"
                              onClick={(e) => {
                                e.stopPropagation();
                                onRetryFrame(frame);
                              }}
                            >
                              Retry
                            </button>
                          )}
                        </div>
                      ) : (
                        <label
                          className={`wb-check-label ${isSelected ? 'is-checked' : ''}`}
                          onClick={(e) => e.stopPropagation()}
                        >
                          <input
                            type="checkbox"
                            className="wb-checkbox"
                            checked={isSelected}
                            onChange={() => onToggleFrameSelect(frame.frameId)}
                          />
                          <span>Use for answers</span>
                        </label>
                      )}
                    </div>

                    {onDeleteFrame && (
                      <button
                        type="button"
                        className="frame-delete-btn"
                        aria-label={`Delete frame ${frame.frameIndex}`}
                        onClick={(e) => {
                          e.stopPropagation();
                          setFrameToDelete(frame);
                        }}
                      >
                        <Trash2 size={14} />
                      </button>
                    )}
                  </div>
                </React.Fragment>
              );
            })}
          </div>

          {/* Pinned Bottom Dropzone */}
          <button
            type="button"
            className="rail-dropzone"
            onClick={() => uploadInputRef.current?.click()}
            disabled={isProcessing}
          >
            <div className="rail-dropzone-title">Add frames</div>
            <div className="rail-dropzone-sub">Drop photos here, or click to browse</div>
          </button>
        </>
      )}
    </aside>
  );
};
