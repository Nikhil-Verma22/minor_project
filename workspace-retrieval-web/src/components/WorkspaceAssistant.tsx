/**
 * WorkspaceAssistant Component (Right Bottom 64%).
 * Evidence-backed natural language workspace querying with confirmed vs provisional styling,
 * inline disambiguation, single-row suggestion strip, and slash command popover.
 */

import React, { useEffect, useMemo, useRef, useState } from 'react';
import { X } from 'lucide-react';
import {
  CertaintyLevel,
  ConversationContext,
  ConversationMessage,
  NLQResult,
  QueryScope,
} from '../nlq/queryTypes';
import { FrameObservationData } from './WorkspaceObservation';
import { getCategoryColor } from '../utils/colors';

interface WorkspaceAssistantProps {
  onAskQuery: (
    query: string,
    context?: ConversationContext,
    scope?: QueryScope,
    forceVLM?: boolean,
    forceSGG?: boolean,
    selectedFrameIds?: string[]
  ) => void;
  queryResult: NLQResult | null;
  pipelineStage: string;
  isEnabled: boolean;
  onSelectEntity?: (id: string | null) => void;
  onSelectHistoricalFrame?: (frameId: string, targetObjectId?: string) => void;
  availableFramesCount?: number;
  selectedFrameIds?: string[];
  frames?: { frameId: string; frameIndex: number }[];
  frameCache?: Map<string, FrameObservationData>;
  colorMap?: Map<string, string>;
  onClosePane?: () => void;
}

interface AssistantTurn extends ConversationMessage {
  isError?: boolean;
  isPlainNotice?: boolean;
}

const SUGGESTION_CHIPS = [
  'Where is the laptop?',
  'What is beside the laptop?',
  'Which objects are on the workspace surface?',
  'Where was my phone last seen?',
  'What changed between frames?',
];

const SLASH_COMMANDS = [
  { command: '/sgg', description: 'Answer strictly from scene graph facts' },
  { command: '/visual', description: 'Ask the visual model directly about the photo' },
];

function formatPredicateText(raw: string): string {
  return raw.replace(/_/g, ' ').trim().toLowerCase();
}

export const WorkspaceAssistant: React.FC<WorkspaceAssistantProps> = ({
  onAskQuery,
  queryResult,
  pipelineStage,
  isEnabled,
  onSelectEntity,
  onSelectHistoricalFrame,
  availableFramesCount = 0,
  selectedFrameIds = [],
  frames = [],
  frameCache,
  colorMap,
  onClosePane,
}) => {
  const [queryText, setQueryText] = useState('');
  const [scope, setScope] = useState<QueryScope>('current');
  const [messages, setMessages] = useState<AssistantTurn[]>([]);
  const [conversationContext, setConversationContext] = useState<ConversationContext>({});
  const [expandedEvidenceIds, setExpandedEvidenceIds] = useState<Set<string>>(new Set());
  const [expandedTraceIds, setExpandedTraceIds] = useState<Set<string>>(new Set());
  const [slashDismissed, setSlashDismissed] = useState(false);

  const inputRef = useRef<HTMLInputElement>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const frameIndexMap = useMemo(() => {
    const map = new Map<string, number>();
    frames.forEach((f) => map.set(f.frameId, f.frameIndex));
    return map;
  }, [frames]);

  const formatFrameTag = (frameId?: string): string => {
    if (!frameId) return 'Frame';
    const idx = frameIndexMap.get(frameId);
    if (idx !== undefined) return `Frame ${idx}`;
    const tail = frameId.replace(/^seq_\d+_frame_/, '').replace(/^frame_/, '');
    const num = Number.parseInt(tail, 10);
    return Number.isFinite(num) ? `Frame ${num}` : frameId;
  };

  // Append incoming NLQResult to conversation thread
  useEffect(() => {
    if (!queryResult) return;

    const newAssistantMsg: AssistantTurn = {
      id: `assistant_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      sender: 'assistant',
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      text: queryResult.answer,
      scope: queryResult.queryPlan.scope,
      result: queryResult,
    };

    setMessages((prev) => {
      const last = prev[prev.length - 1];
      if (last && last.sender === 'assistant' && last.text === queryResult.answer) {
        return prev;
      }
      return [...prev, newAssistantMsg];
    });

    const targetObj = queryResult.queryPlan.targetObject;
    const refObj = queryResult.queryPlan.referenceObject;
    const firstEntityId = queryResult.evidence.objectInstanceIds[0];

    setConversationContext({
      lastTargetEntity: targetObj
        ? {
            instanceId: targetObj.instanceId || firstEntityId,
            category: targetObj.category,
            displayName: targetObj.mention,
            mention: targetObj.mention,
          }
        : firstEntityId
        ? {
            instanceId: firstEntityId,
            displayName: firstEntityId.split('_')[0],
            mention: firstEntityId.split('_')[0],
          }
        : undefined,
      lastReferenceEntity: refObj
        ? {
            instanceId: refObj.instanceId,
            category: refObj.category,
            displayName: refObj.mention,
            mention: refObj.mention,
          }
        : undefined,
      lastFrameId: queryResult.evidence.frameIds[0],
      lastAnswer: queryResult.answer,
      lastSource: queryResult.evidence.source,
      lastObjectIds: queryResult.evidence.objectInstanceIds,
      scope,
    });
  }, [queryResult, scope]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, pipelineStage]);

  const isQuerying = [
    'query_parsing',
    'graph_memory_reasoning',
    'vlm_loading',
    'vlm_reasoning',
  ].includes(pipelineStage);

  const handleSubmit = (
    e?: React.FormEvent,
    customQuery?: string,
    forceVLM?: boolean,
    forceSGG?: boolean
  ) => {
    if (e) e.preventDefault();
    const finalQuery = (customQuery ?? queryText).trim();
    if (!finalQuery || isQuerying) return;

    const isDirectSgg = forceSGG || scope === 'sgg' || /^\s*\/(sgg|graph)\b/i.test(finalQuery);
    const isDirectVlm =
      !isDirectSgg &&
      (forceVLM || scope === 'vlm' || /^\s*\/(visual|vlm|inspect|image)\b/i.test(finalQuery));

    const userMsg: AssistantTurn = {
      id: `user_${Date.now()}`,
      sender: 'user',
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      text: finalQuery,
      scope: isDirectSgg ? 'sgg' : isDirectVlm ? 'vlm' : scope,
    };

    if (selectedFrameIds.length === 0) {
      const noFrameMsg: AssistantTurn = {
        id: `notice_${Date.now() + 1}`,
        sender: 'assistant',
        timestamp: userMsg.timestamp,
        text: 'No frames selected. Tick Use for answers on a frame.',
        isPlainNotice: true,
      };
      setMessages((prev) => [...prev, userMsg, noFrameMsg]);
      setQueryText('');
      return;
    }

    if (!isEnabled) {
      const emptyWorkspaceMsg: AssistantTurn = {
        id: `notice_${Date.now() + 1}`,
        sender: 'assistant',
        timestamp: userMsg.timestamp,
        text: 'Upload a workspace photo before asking questions.',
        isPlainNotice: true,
      };
      setMessages((prev) => [...prev, userMsg, emptyWorkspaceMsg]);
      setQueryText('');
      return;
    }

    setMessages((prev) => [...prev, userMsg]);
    setQueryText('');
    setSlashDismissed(false);

    onAskQuery(
      finalQuery,
      conversationContext,
      isDirectSgg ? 'sgg' : isDirectVlm ? 'vlm' : scope,
      isDirectVlm,
      isDirectSgg,
      selectedFrameIds
    );
  };

  const toggleEvidenceExpand = (id: string) => {
    setExpandedEvidenceIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const toggleTraceExpand = (id: string) => {
    setExpandedTraceIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  // Resolve supporting relationship lines from evidence IDs across cached frames
  const getEvidenceTriplets = (res: NLQResult) => {
    if (!frameCache || res.evidence.source === 'vlm') return [];
    const lines: { key: string; subj: string; pred: string; obj: string; pct: number }[] = [];
    const wantedRelIds = new Set(res.evidence.relationshipIds || []);
    const wantedFrames = new Set(res.evidence.frameIds || []);

    frameCache.forEach((fData, fId) => {
      if (wantedFrames.size > 0 && !wantedFrames.has(fId)) return;
      const objLookup = new Map(fData.objects.map((o) => [o.detectionId, o]));

      fData.relationships.forEach((r) => {
        const matchByRelId = wantedRelIds.has(r.relationId);
        const subjObj = objLookup.get(r.subjectDetectionId);
        const objObj = objLookup.get(r.objectDetectionId);
        const subjId = subjObj?.instanceId || r.subjectDetectionId;
        const objId = objObj?.instanceId || r.objectDetectionId;

        const matchByEntity =
          wantedRelIds.size === 0 &&
          (res.evidence.objectInstanceIds.includes(subjId) ||
            res.evidence.objectInstanceIds.includes(objId));

        if (matchByRelId || matchByEntity) {
          lines.push({
            key: `${fId}_${r.relationId}`,
            subj: subjId,
            pred: formatPredicateText(r.canonicalPredicate || r.predicateModelLabel),
            obj: objId,
            pct: Math.round(r.confidence * 100),
          });
        }
      });
    });

    return lines;
  };

  const renderContextLine = () => {
    if (selectedFrameIds.length === 0) {
      return (
        <>
          No frames selected. Tick <strong>Use for answers</strong> on a frame.
        </>
      );
    }
    if (scope === 'history') {
      return (
        <>
          Answering from <strong>every frame in this sequence</strong>
        </>
      );
    }
    if (scope === 'all') {
      return (
        <>
          Answering from <strong>all stored memory</strong>
        </>
      );
    }
    if (selectedFrameIds.length === 1) {
      return (
        <>
          Answering from <strong>{formatFrameTag(selectedFrameIds[0])}</strong> only
        </>
      );
    }
    return (
      <>
        Answering from <strong>{selectedFrameIds.length} frames</strong>
      </>
    );
  };

  const showSlashPopover =
    !slashDismissed &&
    queryText.startsWith('/') &&
    !queryText.includes(' ') &&
    SLASH_COMMANDS.some((c) => c.command.startsWith(queryText.trim().toLowerCase()));

  return (
    <section className="assistant" aria-label="Workspace assistant">
      {/* Header */}
      <div className="assistant-head">
        <div className="assistant-head-row">
          <div className="assistant-title-wrap">
            <h2 className="assistant-title">Ask</h2>
            {messages.length > 0 && (
              <button
                type="button"
                className="btn-quiet"
                onClick={() => {
                  setMessages([]);
                  setConversationContext({});
                  setExpandedEvidenceIds(new Set());
                  setExpandedTraceIds(new Set());
                }}
              >
                Clear
              </button>
            )}
          </div>

          <div className="seg seg--compact" role="group" aria-label="Query scope">
            <button
              type="button"
              className="seg-btn"
              aria-pressed={scope === 'current'}
              title="Selected frames only"
              onClick={() => setScope('current')}
            >
              Selected
            </button>
            <button
              type="button"
              className="seg-btn"
              aria-pressed={scope === 'history'}
              title="Observation history"
              onClick={() => setScope('history')}
            >
              History
            </button>
            <button
              type="button"
              className="seg-btn"
              aria-pressed={scope === 'all'}
              title="All stored memory"
              onClick={() => setScope('all')}
            >
              All
            </button>
            <button
              type="button"
              className="seg-btn"
              aria-pressed={scope === 'sgg'}
              title="Scene graph only (/sgg)"
              onClick={() => setScope('sgg')}
            >
              Graph
            </button>
            <button
              type="button"
              className="seg-btn"
              aria-pressed={scope === 'vlm'}
              title="Visual model (/visual)"
              onClick={() => setScope('vlm')}
            >
              Visual
            </button>
          </div>

          {onClosePane && (
            <button
              type="button"
              className="pane-close-btn"
              aria-label="Hide Chat panel"
              title="Hide Chat"
              onClick={onClosePane}
            >
              <X size={13} />
            </button>
          )}
        </div>

        <div className="assistant-context-line">{renderContextLine()}</div>
      </div>

      {/* Thread */}
      <div className="assistant-thread">
        {messages.length === 0 ? (
          <div className="assistant-empty-lines">
            <p>Ask where something is, what&rsquo;s next to it, or what changed between frames.</p>
          </div>
        ) : (
          messages.map((msg) => {
            if (msg.sender === 'user') {
              return (
                <div key={msg.id} className="turn-question">
                  <span className="turn-you">You</span>
                  <span>{msg.text}</span>
                </div>
              );
            }

            if (msg.isPlainNotice) {
              return (
                <div key={msg.id} className="turn-answer turn-answer--plain">
                  <p className="turn-body">{msg.text}</p>
                </div>
              );
            }

            if (msg.isError) {
              return (
                <div key={msg.id} className="turn-answer turn-answer--error">
                  <div className="turn-source turn-source--error">Couldn&rsquo;t answer</div>
                  <p className="turn-body">{msg.text}</p>
                </div>
              );
            }

            const res = msg.result;
            const source = res?.evidence.source;
            const certainty: CertaintyLevel = res?.certainty || 'confirmed';
            const isVlm = source === 'vlm' || res?.evidence.provisional === true;
            const isUnsupported =
              !isVlm &&
              (res?.queryPlan.intent === 'unsupported_occluded' || certainty === 'insufficient');

            const primaryFrameId = res?.evidence.frameIds[0];
            const primaryFrameLabel = primaryFrameId ? formatFrameTag(primaryFrameId) : null;
            const primaryObjectId = res?.evidence.objectInstanceIds[0];

            if (isUnsupported && (!res?.ambiguousOptions || res.ambiguousOptions.length === 0)) {
              return (
                <div key={msg.id} className="turn-answer turn-answer--plain">
                  <p className="turn-body">{msg.text}</p>
                  {res?.requiresVLM && (
                    <div className="turn-actions">
                      <button
                        type="button"
                        className="btn-quiet"
                        onClick={() => {
                          const raw = res.queryPlan.rawQuery.replace(/^\s*\/(sgg|graph|visual|vlm)\s*/i, '').trim();
                          handleSubmit(undefined, `/visual ${raw}`, true, false);
                        }}
                      >
                        Try visual model
                      </button>
                    </div>
                  )}
                </div>
              );
            }

            const sourceLine = isVlm
              ? 'From the visual model, not confirmed'
              : source === 'workspace_memory'
              ? primaryFrameLabel
                ? `From memory, last seen in ${primaryFrameLabel}`
                : 'From memory'
              : primaryFrameLabel
              ? `From the scene graph, ${primaryFrameLabel}`
              : 'From the scene graph';

            const evidenceTriplets = !isVlm && res ? getEvidenceTriplets(res) : [];
            const isEvidenceExpanded = expandedEvidenceIds.has(msg.id);
            const visibleEvidence = isEvidenceExpanded
              ? evidenceTriplets
              : evidenceTriplets.slice(0, 3);
            const extraEvidenceCount = Math.max(0, evidenceTriplets.length - 3);
            const isTraceExpanded = expandedTraceIds.has(msg.id);

            return (
              <div
                key={msg.id}
                className={`turn-answer ${
                  isVlm ? 'turn-answer--provisional' : 'turn-answer--confirmed'
                }`}
              >
                <div
                  className={`turn-source ${
                    isVlm ? 'turn-source--provisional' : 'turn-source--confirmed'
                  }`}
                >
                  {sourceLine}
                </div>

                <p className="turn-body">{msg.text}</p>

                {/* Disambiguation candidate rows inside left border */}
                {res?.ambiguousOptions && res.ambiguousOptions.length > 0 && (
                  <div className="turn-disambig">
                    {res.ambiguousOptions.map((opt) => {
                      const optColor =
                        colorMap?.get(opt.instanceId) ||
                        getCategoryColor(opt.categoryId, opt.instanceId, true);
                      return (
                        <button
                          key={opt.instanceId}
                          type="button"
                          className="disambig-row"
                          onClick={() => {
                            onSelectEntity?.(opt.instanceId);
                            handleSubmit(undefined, `Where is ${opt.instanceId}?`);
                          }}
                        >
                          <span
                            className="swatch"
                            style={{ backgroundColor: optColor }}
                            aria-hidden="true"
                          />
                          <span className="obj-id">{opt.instanceId}</span>
                          <span className="disambig-sub">
                            {opt.frameId ? formatFrameTag(opt.frameId) : opt.displayName}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                )}

                {/* Confirmed triplet evidence (never shown on SmolVLM provisional answers) */}
                {!isVlm && visibleEvidence.length > 0 && (
                  <div className="turn-evidence">
                    {visibleEvidence.map((ev) => (
                      <div key={ev.key} className="turn-evidence-line">
                        <span className="turn-evidence-id">{ev.subj}</span> {ev.pred}{' '}
                        <span className="turn-evidence-id">{ev.obj}</span>, {ev.pct}%
                      </div>
                    ))}
                    {extraEvidenceCount > 0 && (
                      <div>
                        <button
                          type="button"
                          className="btn-quiet"
                          onClick={() => toggleEvidenceExpand(msg.id)}
                        >
                          {isEvidenceExpanded ? 'Show fewer' : `and ${extraEvidenceCount} more`}
                        </button>
                      </div>
                    )}
                  </div>
                )}

                {/* Turn Actions */}
                <div className="turn-actions">
                  {primaryFrameId && onSelectHistoricalFrame && (
                    <button
                      type="button"
                      className="btn"
                      onClick={() =>
                        onSelectHistoricalFrame(
                          primaryFrameId,
                          isVlm ? undefined : primaryObjectId
                        )
                      }
                    >
                      {isVlm ? `Open ${primaryFrameLabel}` : `Show in ${primaryFrameLabel}`}
                    </button>
                  )}

                  {res && res.reasoningTrace && res.reasoningTrace.length > 0 && (
                    <button
                      type="button"
                      className="btn-quiet"
                      onClick={() => toggleTraceExpand(msg.id)}
                    >
                      {isTraceExpanded ? 'Hide trace' : 'How did I answer?'}
                    </button>
                  )}
                </div>

                {isTraceExpanded && res?.reasoningTrace && (
                  <div className="turn-trace-box">
                    <ol className="turn-trace-list">
                      {res.reasoningTrace.map((step, idx) => (
                        <li key={idx}>{step}</li>
                      ))}
                    </ol>
                  </div>
                )}
              </div>
            );
          })
        )}

        {/* Loading indicator */}
        {isQuerying && (
          <div
            className={`turn-answer ${
              pipelineStage === 'vlm_loading' || pipelineStage === 'vlm_reasoning'
                ? 'turn-answer--provisional'
                : 'turn-answer--confirmed'
            }`}
          >
            <div
              className={`turn-source ${
                pipelineStage === 'vlm_loading' || pipelineStage === 'vlm_reasoning'
                  ? 'turn-source--provisional'
                  : 'turn-source--confirmed'
              }`}
            >
              {pipelineStage === 'vlm_loading' || pipelineStage === 'vlm_reasoning'
                ? 'Loading the visual model…'
                : 'Searching scene graph…'}
            </div>
            <div className="frame-progress-track" aria-hidden="true">
              <div className="frame-progress-bar" />
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Single Horizontal Suggestion Row */}
      <div className="assistant-suggestions" aria-label="Suggested questions">
        {SUGGESTION_CHIPS.map((q) => (
          <button
            key={q}
            type="button"
            className="suggestion-chip"
            onClick={() => {
              setQueryText(q);
              inputRef.current?.focus();
            }}
            disabled={isQuerying}
          >
            {q}
          </button>
        ))}
      </div>

      {/* Composer & Slash Autocomplete Popover */}
      <div className="assistant-composer-wrap">
        {showSlashPopover && (
          <div className="slash-popover" role="listbox" aria-label="Slash commands">
            {SLASH_COMMANDS.filter((c) =>
              c.command.startsWith(queryText.trim().toLowerCase())
            ).map((cmd) => (
              <button
                key={cmd.command}
                type="button"
                role="option"
                aria-selected={false}
                className="slash-popover-row"
                onClick={() => {
                  setQueryText(`${cmd.command} `);
                  setSlashDismissed(true);
                  inputRef.current?.focus();
                }}
              >
                <span className="composer-hint-cmd">{cmd.command}</span>
                <span className="slash-popover-desc">{cmd.description}</span>
              </button>
            ))}
          </div>
        )}

        <form onSubmit={(e) => handleSubmit(e)} className="assistant-composer">
          <div className="composer-row">
            <input
              ref={inputRef}
              type="text"
              className="composer-input"
              aria-label="Ask a question about the workspace"
              placeholder="Where did I leave my headphones?"
              value={queryText}
              onChange={(e) => {
                setQueryText(e.target.value);
                setSlashDismissed(false);
              }}
              onKeyDown={(e) => {
                if (e.key === 'Escape' && showSlashPopover) {
                  e.stopPropagation();
                  setSlashDismissed(true);
                }
              }}
              disabled={isQuerying}
            />
            <button
              type="submit"
              className="btn-primary"
              disabled={!queryText.trim() || isQuerying}
            >
              Ask
            </button>
          </div>
          <div className="composer-hint">
            Start with <span className="composer-hint-cmd">/sgg</span> to use only the scene graph,
            or <span className="composer-hint-cmd">/visual</span> to ask the visual model.
            {availableFramesCount > 0 ? '' : ''}
          </div>
        </form>
      </div>
    </section>
  );
};
