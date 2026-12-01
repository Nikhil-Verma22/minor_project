/**
 * DiagnosticsPanel Component (Bottom-Right Popover).
 * Anchored above the status bar Diagnostics button with Telemetry and Session logs tabs.
 */

import React, { useCallback, useEffect, useRef, useState } from 'react';
import { X } from 'lucide-react';
import { SGGInferenceResult } from '../models/sgg/SGGEngine';
import { sessionLogger } from '../logging/sessionLogger';
import { LogRepository } from '../logging/logRepository';
import { SessionLogCategory, SessionLogEvent, SessionLogLevel } from '../logging/logTypes';
import { exportLogsAsCsv, exportLogsAsJson } from '../logging/logExport';

interface DiagnosticsPanelProps {
  isOpen: boolean;
  onClose: () => void;
  sggResult: SGGInferenceResult | null;
  instanceCount: number;
  frameCount: number;
}

export const DiagnosticsPanel: React.FC<DiagnosticsPanelProps> = ({
  isOpen,
  onClose,
  sggResult,
  instanceCount,
  frameCount,
}) => {
  const popoverRef = useRef<HTMLDivElement>(null);
  const [activeTab, setActiveTab] = useState<'telemetry' | 'logs'>('telemetry');
  const [hasWebGpu, setHasWebGpu] = useState<boolean | null>(null);

  const [logs, setLogs] = useState<SessionLogEvent[]>([]);
  const [selectedCategory, setSelectedCategory] = useState<SessionLogCategory | 'all'>('all');
  const [selectedLevel, setSelectedLevel] = useState<SessionLogLevel | 'all'>('all');
  const [searchTerm, setSearchTerm] = useState('');
  const [inspectedEvent, setInspectedEvent] = useState<SessionLogEvent | null>(null);
  const [copiedJson, setCopiedJson] = useState(false);

  useEffect(() => {
    if ('gpu' in navigator && (navigator as { gpu?: { requestAdapter?: () => Promise<unknown> } }).gpu) {
      (navigator as { gpu: { requestAdapter: () => Promise<unknown> } }).gpu
        .requestAdapter()
        .then((adapter) => setHasWebGpu(!!adapter))
        .catch(() => setHasWebGpu(false));
    } else {
      setHasWebGpu(false);
    }
  }, []);

  const loadLogs = useCallback(async () => {
    const currentSessionId = sessionLogger.getSessionId();
    const fetchedLogs = await LogRepository.getLogs({
      sessionId: currentSessionId,
      category: selectedCategory,
      level: selectedLevel,
      searchTerm: searchTerm.trim() || undefined,
      limit: 200,
    });
    setLogs(fetchedLogs);
  }, [selectedCategory, selectedLevel, searchTerm]);

  useEffect(() => {
    if (!isOpen) return;
    if (activeTab === 'logs') {
      loadLogs();
      const unsubscribe = sessionLogger.subscribe(() => loadLogs());
      return unsubscribe;
    }
  }, [isOpen, activeTab, loadLogs]);

  // Close on Escape or click outside
  useEffect(() => {
    if (!isOpen) return;
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (inspectedEvent) {
          setInspectedEvent(null);
        } else {
          onClose();
        }
      }
    };
    const handleMouseDown = (e: MouseEvent) => {
      if (inspectedEvent) return;
      const target = e.target as HTMLElement;
      if (target.closest('[aria-controls="diagnostics-popover"]')) return;
      if (popoverRef.current && !popoverRef.current.contains(target)) {
        onClose();
      }
    };
    document.addEventListener('keydown', handleKey);
    document.addEventListener('mousedown', handleMouseDown);
    return () => {
      document.removeEventListener('keydown', handleKey);
      document.removeEventListener('mousedown', handleMouseDown);
    };
  }, [isOpen, onClose, inspectedEvent]);

  const copyEventJson = () => {
    if (!inspectedEvent) return;
    navigator.clipboard.writeText(JSON.stringify(inspectedEvent, null, 2));
    setCopiedJson(true);
    setTimeout(() => setCopiedJson(false), 1800);
  };

  if (!isOpen) return null;

  const providerDisplay = sggResult
    ? sggResult.executionProvider === 'webgpu'
      ? 'WebGPU'
      : sggResult.executionProvider === 'wasm'
      ? 'WASM SIMD'
      : 'Local service'
    : 'WASM SIMD';

  return (
    <>
      <div
        id="diagnostics-popover"
        ref={popoverRef}
        role="dialog"
        aria-label="Diagnostics"
        className={`diag-popover ${activeTab === 'logs' ? 'diag-popover--logs' : ''}`}
      >
        {/* Header Tabs + Close */}
        <div className="diag-head">
          <div className="tabs" role="tablist" aria-label="Diagnostics sections">
            <button
              type="button"
              role="tab"
              id="diag-tab-telemetry"
              aria-selected={activeTab === 'telemetry'}
              aria-controls="diag-panel-telemetry"
              className="tab-btn"
              onClick={() => setActiveTab('telemetry')}
            >
              Telemetry
            </button>
            <button
              type="button"
              role="tab"
              id="diag-tab-logs"
              aria-selected={activeTab === 'logs'}
              aria-controls="diag-panel-logs"
              className="tab-btn"
              onClick={() => setActiveTab('logs')}
            >
              <span>Session logs</span>
              {logs.length > 0 && <span className="tab-count">{logs.length}</span>}
            </button>
          </div>

          <button
            type="button"
            className="btn-quiet"
            aria-label="Close diagnostics"
            onClick={onClose}
          >
            <X size={14} />
          </button>
        </div>

        {/* Telemetry Tab */}
        {activeTab === 'telemetry' ? (
          <div id="diag-panel-telemetry" role="tabpanel" aria-labelledby="diag-tab-telemetry">
            <dl className="diag-dl">
              <dt>Execution provider</dt>
              <dd>{providerDisplay}</dd>

              <dt>WebGPU</dt>
              <dd>{hasWebGpu ? 'Available' : 'Not detected'}</dd>

              <dt>Detector checkpoint</dt>
              <dd className="mono">react_pp_yolo12n.onnx</dd>

              <dt>Preprocess</dt>
              <dd>{sggResult ? `${sggResult.timings.preprocessMs} ms` : '—'}</dd>

              <dt>Inference</dt>
              <dd>{sggResult ? `${sggResult.timings.inferenceMs} ms` : '—'}</dd>

              <dt>Postprocess</dt>
              <dd>{sggResult ? `${sggResult.timings.postprocessMs} ms` : '—'}</dd>

              <dt>Total</dt>
              <dd>{sggResult ? `${sggResult.timings.totalMs} ms` : '—'}</dd>

              <dt>Stored frames</dt>
              <dd>{frameCount}</dd>

              <dt>Stored objects</dt>
              <dd>{instanceCount}</dd>
            </dl>

            {!sggResult && (
              <p className="diag-foot-note">Timings fill in after the next upload.</p>
            )}
          </div>
        ) : (
          /* Session Logs Tab */
          <div
            id="diag-panel-logs"
            role="tabpanel"
            aria-labelledby="diag-tab-logs"
            className="diag-logs-wrap"
          >
            <div className="diag-logs-toolbar">
              <input
                type="text"
                className="diag-search-input"
                aria-label="Search session logs"
                placeholder="Search logs by keyword or ID..."
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
              />

              <select
                className="wb-select wb-select--compact"
                aria-label="Filter log level"
                value={selectedLevel}
                onChange={(e) => setSelectedLevel(e.target.value as SessionLogLevel | 'all')}
              >
                <option value="all">All levels</option>
                <option value="info">Info</option>
                <option value="warn">Warn</option>
                <option value="error">Error</option>
                <option value="debug">Debug</option>
              </select>

              <select
                className="wb-select wb-select--compact"
                aria-label="Filter log category"
                value={selectedCategory}
                onChange={(e) => setSelectedCategory(e.target.value as SessionLogCategory | 'all')}
              >
                <option value="all">All categories</option>
                <option value="upload">Upload</option>
                <option value="inference">Inference</option>
                <option value="frame">Frame</option>
                <option value="detection">Detection</option>
                <option value="identity">Identity</option>
                <option value="scene_graph">Scene graph</option>
                <option value="query">Query</option>
                <option value="vlm">VLM</option>
                <option value="deletion">Deletion</option>
                <option value="memory">Memory</option>
              </select>

              <button
                type="button"
                className="btn-quiet"
                onClick={() => exportLogsAsJson(sessionLogger.getSessionId())}
              >
                Export JSON
              </button>
              <button
                type="button"
                className="btn-quiet"
                onClick={() => exportLogsAsCsv(sessionLogger.getSessionId())}
              >
                Export CSV
              </button>
            </div>

            <div className="diag-logs-scroll">
              {logs.length === 0 ? (
                <div className="inspector-empty">No session logs match the active filter.</div>
              ) : (
                logs.map((log) => {
                  const timeStr = log.timestamp.split('T')[1]?.split('.')[0] || log.timestamp;
                  return (
                    <button
                      key={log.logId}
                      type="button"
                      className="diag-log-row"
                      onClick={() => setInspectedEvent(log)}
                    >
                      <span className="diag-log-time">{timeStr}</span>
                      <span className="diag-log-cat">{log.category.replace(/_/g, ' ')}</span>
                      <span className="diag-log-msg">{log.message}</span>
                      {log.level === 'warn' && <span className="diag-log-level-warn">warn</span>}
                      {log.level === 'error' && <span className="diag-log-level-error">error</span>}
                    </button>
                  );
                })
              )}
            </div>
          </div>
        )}
      </div>

      {/* JSON Log Inspector Modal */}
      {inspectedEvent && (
        <div className="wb-modal-backdrop" onClick={() => setInspectedEvent(null)}>
          <div
            className="wb-modal-card wb-modal-card--wide"
            role="dialog"
            aria-modal="true"
            aria-labelledby="log-detail-title"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="wb-modal-head">
              <h4 id="log-detail-title" className="wb-modal-title">
                Event <span className="mono">{inspectedEvent.eventType}</span>
              </h4>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <button type="button" className="btn-quiet" onClick={copyEventJson}>
                  {copiedJson ? 'Copied' : 'Copy JSON'}
                </button>
                <button
                  type="button"
                  className="btn-quiet"
                  aria-label="Close JSON inspector"
                  onClick={() => setInspectedEvent(null)}
                >
                  <X size={14} />
                </button>
              </div>
            </div>

            <div className="wb-modal-body">
              <p>{inspectedEvent.message}</p>
              <pre className="wb-modal-pre">{JSON.stringify(inspectedEvent, null, 2)}</pre>
            </div>
          </div>
        </div>
      )}
    </>
  );
};
