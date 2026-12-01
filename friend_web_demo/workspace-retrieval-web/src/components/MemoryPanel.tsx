/**
 * MemoryPanel.
 * Visualises the Selective Scene-Graph Memory:
 *  - session totals (forward passes run vs. frames, model time saved, flicker suppressed);
 *  - a per-frame decision strip (FULL / SELECTIVE / REUSE with % of image changed);
 *  - the decision card for the active frame (why, what was kept, what was recomputed);
 *  - a relationship validity timeline (each edge as a bar over the frames it was valid).
 */

import React, { useMemo } from 'react';
import { MemoryLedgerRecord, EdgeTrackRecord, FrameRecord } from '../memory/memoryTypes';

interface MemoryPanelProps {
  ledger: MemoryLedgerRecord[];
  edgeTracks: EdgeTrackRecord[];
  frames: FrameRecord[];
  activeFrameId: string | null;
  memoryEnabled: boolean;
  onToggleMemory: (enabled: boolean) => void;
  showChangeOverlay: boolean;
  onToggleChangeOverlay: (show: boolean) => void;
  onActivateFrame: (frameId: string) => void;
  onRunDemo?: () => void;
  demoRunning?: boolean;
}

const MODE_LABEL: Record<MemoryLedgerRecord['mode'], string> = {
  full: 'Full',
  selective: 'Selective',
  reuse: 'Reuse',
};

const MODE_HINT: Record<MemoryLedgerRecord['mode'], string> = {
  full: 'Scene graph built from scratch',
  selective: 'Model ran; only changed objects were updated in memory',
  reuse: 'Model skipped; remembered scene graph reused',
};

const fmtMs = (ms: number) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`);

export const MemoryPanel: React.FC<MemoryPanelProps> = ({
  ledger,
  edgeTracks,
  frames,
  activeFrameId,
  memoryEnabled,
  onToggleMemory,
  showChangeOverlay,
  onToggleChangeOverlay,
  onActivateFrame,
  onRunDemo,
  demoRunning,
}) => {
  const frameIdByIndex = useMemo(() => {
    const m = new Map<number, string>();
    for (const l of ledger) m.set(l.frameIndex, l.frameId);
    return m;
  }, [ledger]);

  const totals = useMemo(() => {
    const ran = ledger.filter((l) => !l.sggSkipped);
    const sggMs = ran.map((l) => l.sggMs).filter((x) => x > 0).sort((a, b) => a - b);
    const typical = sggMs.length ? sggMs[Math.floor(sggMs.length / 2)] : 0;
    const skipped = ledger.length - ran.length;
    return {
      frames: ledger.length,
      passes: ran.length,
      skipped,
      savedMs: skipped * typical,
      typicalMs: typical,
      held: ledger.reduce((a, l) => a + (l.stats?.objects.held || 0), 0),
      suppressed: ledger.reduce((a, l) => a + (l.stats?.edges.suppressed || 0), 0),
      preserved: ledger.reduce((a, l) => a + (l.stats?.edges.preserved || 0), 0),
      pairsNeeded: ran.reduce((a, l) => a + (l.stats?.dirtyPairs || 0), 0),
      pairsAll: ledger.reduce((a, l) => a + (l.stats?.totalPairs || 0), 0),
      ...(() => {
        // Relation-head pairs actually scored vs. what the original single-graph model scores on every photo
        let lastAll = 0;
        let original = 0;
        let scored = 0;
        let known = false;
        for (const l of ledger) {
          if (l.pairStats?.allPairs) {
            lastAll = l.pairStats.allPairs;
            known = true;
          }
          original += l.pairStats?.allPairs ?? lastAll;
          scored += l.pairStats?.pairsEvaluated ?? 0;
        }
        return { pairsOriginal: known ? original : 0, pairsScored: scored };
      })(),
    };
  }, [ledger]);

  const active = ledger.find((l) => l.frameId === activeFrameId) || ledger[ledger.length - 1] || null;

  const maxIndex = ledger.length ? ledger[ledger.length - 1].frameIndex : 0;
  const minIndex = ledger.length ? ledger[0].frameIndex : 0;
  const span = Math.max(1, maxIndex - minIndex + 1);

  const timelineRows = useMemo(() => {
    const strong = edgeTracks
      .map((t) => {
        const covered = t.intervals.reduce(
          (a, iv) => a + ((iv.endFrameIndex ?? maxIndex) - iv.startFrameIndex + 1),
          0
        );
        return { t, covered };
      })
      .filter((r) => !r.t.subjectId.startsWith('workspace_surface') || r.t.intervals.length > 1)
      .sort((a, b) => b.t.intervals.length - a.t.intervals.length || b.covered - a.covered)
      .slice(0, 12);
    return strong.map((r) => r.t);
  }, [edgeTracks, maxIndex]);

  if (!memoryEnabled && ledger.length === 0) {
    return (
      <div className="mem-panel">
        <MemoryHeader memoryEnabled={memoryEnabled} onToggleMemory={onToggleMemory} showChangeOverlay={showChangeOverlay} onToggleChangeOverlay={onToggleChangeOverlay} onRunDemo={onRunDemo} demoRunning={demoRunning} />
        <div className="inspector-empty">Selective memory is off: every photo runs the full model (baseline).</div>
      </div>
    );
  }

  if (ledger.length === 0) {
    return (
      <div className="mem-panel">
        <MemoryHeader memoryEnabled={memoryEnabled} onToggleMemory={onToggleMemory} showChangeOverlay={showChangeOverlay} onToggleChangeOverlay={onToggleChangeOverlay} onRunDemo={onRunDemo} demoRunning={demoRunning} />
        <div className="inspector-empty">
          Add photos of the same desk from a fixed camera. The first photo builds the scene graph; later photos only
          update what changed.
        </div>
        {onRunDemo && (
          <button type="button" className="btn" disabled={demoRunning} onClick={onRunDemo}>
            {demoRunning ? 'Playing desk demo…' : 'Play desk demo (21 photos)'}
          </button>
        )}
      </div>
    );
  }

  return (
    <div className="mem-panel">
      <MemoryHeader memoryEnabled={memoryEnabled} onToggleMemory={onToggleMemory} showChangeOverlay={showChangeOverlay} onToggleChangeOverlay={onToggleChangeOverlay} onRunDemo={onRunDemo} demoRunning={demoRunning} />

      <div className="mem-kpis">
        <div className="mem-kpi">
          <span className="mem-kpi-num">
            {totals.passes}
            <span className="mem-kpi-of">/{totals.frames}</span>
          </span>
          <span className="mem-kpi-label">model runs per photos</span>
        </div>
        <div className="mem-kpi">
          <span className="mem-kpi-num mem-c-reuse">{totals.savedMs > 0 ? fmtMs(totals.savedMs) : '0 ms'}</span>
          <span className="mem-kpi-label">model time saved</span>
        </div>
        {totals.pairsOriginal > 0 ? (
          <div className="mem-kpi" title={`Relation-head pairs scored (${totals.pairsScored.toLocaleString()}) vs. pairs the original single-graph model scores (${totals.pairsOriginal.toLocaleString()})`}>
            <span className="mem-kpi-num mem-c-reuse">
              {totals.pairsOriginal > 0 ? `${((totals.pairsScored / totals.pairsOriginal) * 100).toFixed(totals.pairsScored / totals.pairsOriginal < 0.1 ? 1 : 0)}%` : '—'}
            </span>
            <span className="mem-kpi-label">of relation pairs scored</span>
          </div>
        ) : (
          <div className="mem-kpi">
            <span className="mem-kpi-num">{totals.preserved}</span>
            <span className="mem-kpi-label">relations kept from memory</span>
          </div>
        )}
        <div className="mem-kpi">
          <span className="mem-kpi-num mem-c-selective">{totals.suppressed + totals.held}</span>
          <span className="mem-kpi-label">flickers blocked</span>
        </div>
      </div>

      <div className="mem-section-title">Update decision per photo</div>
      <div className="mem-strip" role="list">
        {ledger.map((l) => (
          <button
            key={l.frameId}
            type="button"
            role="listitem"
            className={`mem-strip-cell mem-bg-${l.mode} ${active?.frameId === l.frameId ? 'is-active' : ''}`}
            title={`Frame ${l.frameIndex}: ${MODE_LABEL[l.mode]} — ${l.reason}`}
            onClick={() => onActivateFrame(l.frameId)}
          >
            <span className="mem-strip-idx">F{l.frameIndex}</span>
            <span className="mem-strip-mode">{MODE_LABEL[l.mode]}</span>
            <span className="mem-strip-bar" aria-hidden="true">
              <span style={{ width: `${Math.min(100, Math.round((l.change?.rawChangedRatio ?? 1) * 100))}%` }} />
            </span>
          </button>
        ))}
      </div>
      <div className="mem-legend">
        <span><i className="mem-dot mem-bg-full" />Full rebuild</span>
        <span><i className="mem-dot mem-bg-selective" />Selective update</span>
        <span><i className="mem-dot mem-bg-reuse" />Reused (model skipped)</span>
      </div>

      {active && (
        <div className="mem-card">
          <div className="mem-card-head">
            <span className={`mem-badge mem-bg-${active.mode}`}>{MODE_LABEL[active.mode]}</span>
            <span className="mem-card-title">Frame {active.frameIndex}</span>
            <span className="mem-card-meta">
              {active.change ? `${(active.change.rawChangedRatio * 100).toFixed(1)}% changed · detector ${active.change.timeMs.toFixed(1)} ms` : 'first photo'}
              {' · '}
              {active.sggSkipped ? <b className="mem-c-reuse">model skipped</b> : `model ${fmtMs(active.sggMs)}`}
            </span>
          </div>
          <div className="mem-card-reason">{MODE_HINT[active.mode]}. {active.reason}.</div>
          <div className="mem-grid">
            <div className="mem-grid-col">
              <div className="mem-grid-h">Objects</div>
              <Stat label="unchanged" value={active.stats.objects.stable} />
              <Stat label="updated" value={active.stats.objects.updated} tone="selective" />
              <Stat label="new" value={active.stats.objects.new} tone="full" />
              <Stat label="held (missed by detector)" value={active.stats.objects.held} tone="reuse" />
              <Stat label="missing (left changed area)" value={active.stats.objects.missing} tone="error" />
            </div>
            <div className="mem-grid-col">
              <div className="mem-grid-h">Relations</div>
              <Stat label="kept from memory" value={active.stats.edges.preserved} tone="reuse" />
              <Stat label="re-confirmed" value={active.stats.edges.reconfirmed} />
              <Stat label="added" value={active.stats.edges.added} tone="full" />
              <Stat label="invalidated" value={active.stats.edges.invalidated} tone="error" />
              <Stat label="flicker suppressed" value={active.stats.edges.suppressed} tone="selective" />
            </div>
          </div>
          {active.pairStats?.split ? (
            <div className="mem-pairs">
              <span>
                Relation head scored{' '}
                <span className="muted-note">({active.pairStats.policy || 'selected pairs'})</span>
              </span>
              <b>
                {active.pairStats.pairsEvaluated.toLocaleString()} / {active.pairStats.allPairs.toLocaleString()} pairs ·{' '}
                {fmtMs(active.pairStats.relMs)}
              </b>
            </div>
          ) : (
            <div className="mem-pairs">
              <span>Object pairs that needed new relation inference</span>
              <b>
                {active.sggSkipped ? 0 : active.stats.dirtyPairs} / {active.stats.totalPairs}
              </b>
            </div>
          )}
          {active.pairStats?.split && (
            <div className="mem-pairs mem-pairs--sub">
              <span>Detector</span>
              <b>{fmtMs(active.pairStats.detMs)}</b>
            </div>
          )}
          {active.invalidated.length > 0 && (
            <div className="mem-list">
              <div className="mem-grid-h">Ended this frame</div>
              {active.invalidated.slice(0, 5).map((e) => (
                <div key={e.key} className="mem-list-row mem-c-error">
                  {e.subjectId} {e.predicate.replace(/_/g, ' ')} {e.objectId}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      <div className="mem-section-title">Relationship validity timeline</div>
      <div className="mem-timeline" style={{ ['--span' as any]: span }}>
        <div className="mem-tl-axis">
          <span />
          <div className="mem-tl-ticks">
            {Array.from({ length: span }, (_, i) => minIndex + i).map((fi) => (
              <button
                key={fi}
                type="button"
                title={`Frame ${fi}`}
                className={`mem-tl-tick ${frameIdByIndex.get(fi) === active?.frameId ? 'is-active' : ''}`}
                onClick={() => {
                  const id = frameIdByIndex.get(fi);
                  if (id) onActivateFrame(id);
                }}
              >
                {span <= 12 || fi === minIndex || fi % 5 === 0 || frameIdByIndex.get(fi) === active?.frameId ? fi : '·'}
              </button>
            ))}
          </div>
        </div>
        {timelineRows.length === 0 && <div className="inspector-empty">No relations recorded yet.</div>}
        {timelineRows.map((t) => (
          <div key={t.key} className="mem-tl-row" title={`${t.subjectId} ${t.predicate} ${t.objectId}`}>
            <span className="mem-tl-label">
              {t.subjectId} <em>{t.predicate.replace(/_/g, ' ')}</em> {t.objectId}
            </span>
            <div className="mem-tl-track">
              {t.intervals.map((iv, i) => {
                const end = iv.endFrameIndex ?? maxIndex;
                const left = ((iv.startFrameIndex - minIndex) / span) * 100;
                const width = ((end - iv.startFrameIndex + 1) / span) * 100;
                return (
                  <span
                    key={i}
                    className={`mem-tl-bar ${iv.endFrameIndex === null ? 'is-open' : ''}`}
                    style={{ left: `${left}%`, width: `${width}%` }}
                    title={`valid F${iv.startFrameIndex}–${iv.endFrameIndex === null ? 'now' : `F${iv.endFrameIndex}`}`}
                  />
                );
              })}
            </div>
          </div>
        ))}
      </div>
      <div className="inspector-foot-note">
        Frames: {frames.length}. Each bar is one stretch of time in which a relation held. Memory stores these intervals
        instead of re-deriving every relation from scratch on every photo.
      </div>
    </div>
  );
};

const MemoryHeader: React.FC<{
  memoryEnabled: boolean;
  onToggleMemory: (v: boolean) => void;
  showChangeOverlay: boolean;
  onToggleChangeOverlay: (v: boolean) => void;
  onRunDemo?: () => void;
  demoRunning?: boolean;
}> = ({ memoryEnabled, onToggleMemory, showChangeOverlay, onToggleChangeOverlay, onRunDemo, demoRunning }) => (
  <div className="mem-head">
    {onRunDemo && (
      <button type="button" className="btn-quiet mem-replay" disabled={demoRunning} onClick={onRunDemo} title="Clear memory and replay the 21-photo desk demo">
        {demoRunning ? 'Playing…' : 'Replay demo'}
      </button>
    )}
    <div className="seg seg--compact" role="group" aria-label="Memory mode">
      <button type="button" className="seg-btn" aria-pressed={memoryEnabled} onClick={() => onToggleMemory(true)}>
        Selective memory
      </button>
      <button type="button" className="seg-btn" aria-pressed={!memoryEnabled} onClick={() => onToggleMemory(false)}>
        Baseline
      </button>
    </div>
    <label className="wb-check-label mem-overlay-toggle">
      <input type="checkbox" checked={showChangeOverlay} onChange={(e) => onToggleChangeOverlay(e.target.checked)} />
      <span>Show changed areas</span>
    </label>
  </div>
);

const Stat: React.FC<{ label: string; value: number; tone?: 'full' | 'selective' | 'reuse' | 'error' }> = ({ label, value, tone }) => (
  <div className={`mem-stat ${value === 0 ? 'is-zero' : ''}`}>
    <span className="mem-stat-label">{label}</span>
    <span className={`mem-stat-val ${tone ? `mem-c-${tone}` : ''}`}>{value}</span>
  </div>
);
