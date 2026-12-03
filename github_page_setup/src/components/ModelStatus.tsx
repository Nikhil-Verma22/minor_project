/**
 * ModelStatus Component (Bottom Status Bar, 30px).
 * Displays detector readiness, workspace memory summary, SmolVLM status,
 * and triggers the Diagnostics popover.
 */

import React from 'react';
import { ModelStatus as SggStatus } from '../models/sgg/SGGEngine';
import { VLMStatus } from '../models/vlm/VLMEngine';
import { PipelineStage } from '../pipeline/pipelineTypes';

interface ModelStatusProps {
  sggStatus: SggStatus;
  vlmStatus: VLMStatus;
  pipelineStage: PipelineStage;
  instanceCount: number;
  frameCount: number;
  isDiagnosticsOpen: boolean;
  onToggleDiagnostics: () => void;
}

export const ModelStatus: React.FC<ModelStatusProps> = ({
  sggStatus,
  vlmStatus,
  pipelineStage,
  instanceCount,
  frameCount,
  isDiagnosticsOpen,
  onToggleDiagnostics,
}) => {
  const getProviderLabel = (provider: string): string => {
    switch (provider) {
      case 'webgpu':
        return 'REACT++ on WebGPU';
      case 'wasm':
        return 'REACT++ on WASM SIMD';
      case 'local_service':
        return 'REACT++ on Local Service';
      default:
        return 'REACT++ initializing';
    }
  };

  const sggHasError = Boolean(sggStatus.error);
  const sggDotClass = sggHasError
    ? 'status-dot--error'
    : sggStatus.loaded
    ? 'status-dot--ready'
    : '';

  const sggStateLabel = sggHasError
    ? 'Detector failed to load'
    : sggStatus.loaded
    ? 'Detector ready'
    : 'Detector loading';

  const isVlmLoading = pipelineStage === 'vlm_loading' || pipelineStage === 'vlm_reasoning';
  const vlmDotClass = vlmStatus.error
    ? 'status-dot--error'
    : vlmStatus.loaded
    ? 'status-dot--ready'
    : isVlmLoading
    ? 'status-dot--loading'
    : '';

  const vlmStateText = vlmStatus.error
    ? 'SmolVLM failed'
    : vlmStatus.loaded
    ? 'SmolVLM ready'
    : isVlmLoading
    ? 'SmolVLM loading'
    : 'SmolVLM on standby';

  return (
    <footer className="status-bar" aria-label="System status">
      <div className="status-item" title="REACT++ YOLO12n scene graph engine">
        <span className={`status-dot ${sggDotClass}`} aria-hidden="true" />
        <span>{sggStateLabel}</span>
        {!sggHasError && sggStatus.loaded && (
          <span className="status-value">{getProviderLabel(sggStatus.provider)}</span>
        )}
      </div>

      <div className="status-item" title="Persistent workspace memory in IndexedDB">
        <span>Memory</span>
        <span className="status-value">
          {instanceCount} object{instanceCount === 1 ? '' : 's'} across {frameCount} frame{frameCount === 1 ? '' : 's'}
        </span>
      </div>

      <div className="status-item status-item--vlm" title="SmolVLM-500M visual language model">
        <span className={`status-dot ${vlmDotClass}`} aria-hidden="true" />
        <span>Visual model</span>
        <span className="status-value">{vlmStateText}</span>
      </div>

      <div className="status-diag-wrap">
        <button
          type="button"
          className="btn-quiet"
          aria-expanded={isDiagnosticsOpen}
          aria-controls="diagnostics-popover"
          onClick={onToggleDiagnostics}
        >
          Diagnostics
        </button>
      </div>
    </footer>
  );
};
