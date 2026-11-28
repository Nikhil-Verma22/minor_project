/**
 * BoundingBoxOverlay Component.
 * Focus-based SGG visualization overlay adhering to unified class colors
 * and crisp SVG geometry without visual clutter.
 */

import React from 'react';
import { SGGObjectDetection, SGGRelation } from '../models/sgg/SGGEngine';
import { getCategoryColor, isObjectUnmapped } from '../utils/colors';

export type OverlayMode = 'focus' | 'relationships' | 'objects' | 'clean';

interface BoundingBoxOverlayProps {
  objects: SGGObjectDetection[];
  relationships: SGGRelation[];
  imgWidth: number;
  imgHeight: number;
  mode?: OverlayMode;
  masterOpacity?: number; // 0.0 to 1.0
  hoveredId: string | null;
  onHover: (id: string | null) => void;
  selectedId: string | null;
  onSelect: (id: string | null) => void;
  colorMap?: Map<string, string>;
  isEntityMatch?: (id1: string | null | undefined, id2: string | null | undefined) => boolean;
}

function formatPredicateText(raw: string): string {
  return raw.replace(/_/g, ' ').trim().toLowerCase();
}

export const BoundingBoxOverlay: React.FC<BoundingBoxOverlayProps> = ({
  objects,
  relationships,
  imgWidth,
  imgHeight,
  mode = 'focus',
  masterOpacity = 1.0,
  hoveredId,
  onHover,
  selectedId,
  onSelect,
  colorMap,
  isEntityMatch,
}) => {
  if (imgWidth === 0 || imgHeight === 0) return null;

  if (mode === 'clean' || masterOpacity <= 0.01) {
    return (
      <svg
        className="viewer-svg-overlay"
        viewBox={`0 0 ${imgWidth} ${imgHeight}`}
        preserveAspectRatio="none"
      >
        <rect
          width={imgWidth}
          height={imgHeight}
          fill="transparent"
          onClick={() => onSelect(null)}
        />
      </svg>
    );
  }

  const checkMatch = (targetId: string | null | undefined, candidateId: string | null | undefined) => {
    if (!targetId || !candidateId) return false;
    if (isEntityMatch) return isEntityMatch(targetId, candidateId);
    return targetId === candidateId;
  };

  const resolveObjColor = (obj: SGGObjectDetection): string => {
    const mappedColor =
      colorMap?.get(obj.detectionId) ||
      (obj.instanceId ? colorMap?.get(obj.instanceId) : undefined);
    if (mappedColor) return mappedColor;
    return getCategoryColor(obj.projectCategory || obj.modelLabel, obj.instanceId, !isObjectUnmapped(obj));
  };

  const boxMap = new Map<string, SGGObjectDetection>();
  objects.forEach((o) => {
    boxMap.set(o.detectionId, o);
    if (o.instanceId) {
      boxMap.set(o.instanceId, o);
    }
  });

  const activeId = selectedId || hoveredId;
  const hasActive = !!activeId;

  const activeObj = hasActive
    ? objects.find(
        (o) => checkMatch(activeId, o.detectionId) || (o.instanceId ? checkMatch(activeId, o.instanceId) : false)
      ) || null
    : null;
  const focusEdgeColor = activeObj ? resolveObjColor(activeObj) : 'var(--ink-2)';

  const connectedRels: SGGRelation[] = [];
  const connectedObjIds = new Set<string>();

  if (hasActive) {
    for (const rel of relationships) {
      const isSubj = checkMatch(activeId, rel.subjectDetectionId);
      const isObj = checkMatch(activeId, rel.objectDetectionId);
      if (isSubj || isObj) {
        connectedRels.push(rel);
        connectedObjIds.add(rel.subjectDetectionId);
        connectedObjIds.add(rel.objectDetectionId);
      }
    }
  }

  let visibleRels: { rel: SGGRelation; isConnectedToActive: boolean; index: number }[] = [];
  if (mode === 'relationships') {
    visibleRels = relationships.map((rel, idx) => ({
      rel,
      isConnectedToActive:
        hasActive &&
        (checkMatch(activeId, rel.subjectDetectionId) || checkMatch(activeId, rel.objectDetectionId)),
      index: idx,
    }));
  } else if (mode === 'focus' && hasActive) {
    visibleRels = connectedRels.map((rel, idx) => ({
      rel,
      isConnectedToActive: true,
      index: idx,
    }));
  }

  const arrowNormalId = 'wb-arrow-neutral';
  const arrowFocusId = 'wb-arrow-focus';

  return (
    <svg
      className="viewer-svg-overlay"
      viewBox={`0 0 ${imgWidth} ${imgHeight}`}
      preserveAspectRatio="none"
    >
      <defs>
        <marker
          id={arrowNormalId}
          markerWidth="6"
          markerHeight="5"
          refX="5"
          refY="2.5"
          orient="auto"
        >
          <polygon points="0 0, 6 2.5, 0 5" fill="var(--ink-2)" />
        </marker>
        <marker
          id={arrowFocusId}
          markerWidth="7"
          markerHeight="5"
          refX="6"
          refY="2.5"
          orient="auto"
        >
          <polygon points="0 0, 7 2.5, 0 5" fill={focusEdgeColor} />
        </marker>
      </defs>

      {/* Background click clears focus */}
      <rect
        width={imgWidth}
        height={imgHeight}
        fill="transparent"
        onClick={() => onSelect(null)}
      />

      {/* 1. Directed Relationship Edges & Sentence-Case Predicate Labels */}
      {visibleRels.map(({ rel, isConnectedToActive, index }) => {
        const subj = boxMap.get(rel.subjectDetectionId);
        const obj = boxMap.get(rel.objectDetectionId);
        if (!subj || !obj) return null;

        const x1 = (subj.bbox[0] + subj.bbox[2]) / 2;
        const y1 = (subj.bbox[1] + subj.bbox[3]) / 2;
        const x2 = (obj.bbox[0] + obj.bbox[2]) / 2;
        const y2 = (obj.bbox[1] + obj.bbox[3]) / 2;

        const dx = x2 - x1;
        const dy = y2 - y1;
        const dist = Math.hypot(dx, dy) || 1;

        const curveOffset = ((index % 2 === 0 ? 1 : -1) * (0.12 + (index % 3) * 0.05)) * dist;
        const normalX = -dy / dist;
        const normalY = dx / dist;

        const cx = (x1 + x2) / 2 + normalX * curveOffset;
        const cy = (y1 + y2) / 2 + normalY * curveOffset;

        const edgeStroke = isConnectedToActive ? focusEdgeColor : 'var(--ink-2)';
        const edgeOpacity = (isConnectedToActive ? 1.0 : 0.7) * masterOpacity;

        const predicateLabel = formatPredicateText(rel.canonicalPredicate || rel.predicateModelLabel);
        const labelWidth = Math.max(36, predicateLabel.length * 6.2 + 8);
        const labelHeight = 16;

        const pillX = Math.min(Math.max(labelWidth / 2 + 4, cx), imgWidth - labelWidth / 2 - 4);
        const pillY = Math.min(Math.max(10, cy), imgHeight - 10);

        const showPredicateLabel = isConnectedToActive || mode === 'relationships';

        return (
          <g key={rel.relationId} style={{ pointerEvents: 'none' }}>
            <path
              d={`M ${x1} ${y1} Q ${cx} ${cy} ${x2} ${y2}`}
              fill="none"
              stroke={edgeStroke}
              strokeWidth={1.25}
              strokeOpacity={edgeOpacity}
              strokeDasharray={rel.provisional ? '4 3' : undefined}
              markerEnd={`url(#${isConnectedToActive ? arrowFocusId : arrowNormalId})`}
            />

            {showPredicateLabel && masterOpacity > 0.15 && (
              <g transform={`translate(${pillX}, ${pillY})`} opacity={masterOpacity}>
                <rect
                  x={-labelWidth / 2}
                  y={-labelHeight / 2}
                  width={labelWidth}
                  height={labelHeight}
                  rx={2}
                  fill="var(--well)"
                  fillOpacity={0.85}
                />
                <text
                  x={0}
                  y={3.5}
                  fill="var(--ink-2)"
                  fontSize="10.5"
                  fontFamily="var(--sans)"
                  fontWeight="500"
                  textAnchor="middle"
                  style={{ userSelect: 'none' }}
                >
                  {predicateLabel}
                </text>
              </g>
            )}
          </g>
        );
      })}

      {/* 2. Object Bounding Boxes & Top-Left Inside Labels (largest behind, smallest on top for easy hover) */}
      {[...objects]
        .sort((a, b) => {
          const aSurf = a.instanceId === 'workspace_surface_001';
          const bSurf = b.instanceId === 'workspace_surface_001';
          if (aSurf && !bSurf) return -1;
          if (!aSurf && bSurf) return 1;
          const areaA = Math.max(0, a.bbox[2] - a.bbox[0]) * Math.max(0, a.bbox[3] - a.bbox[1]);
          const areaB = Math.max(0, b.bbox[2] - b.bbox[0]) * Math.max(0, b.bbox[3] - b.bbox[1]);
          return areaB - areaA;
        })
        .map((obj) => {
        const [x1, y1, x2, y2] = obj.bbox;
        const width = Math.max(0, x2 - x1);
        const height = Math.max(0, y2 - y1);
        const color = resolveObjColor(obj);

        const isFocused =
          checkMatch(activeId, obj.detectionId) ||
          (obj.instanceId ? checkMatch(activeId, obj.instanceId) : false);

        const isConnected =
          !isFocused &&
          hasActive &&
          (connectedObjIds.has(obj.detectionId) ||
            (obj.instanceId ? connectedObjIds.has(obj.instanceId) : false));

        const isSelected =
          checkMatch(selectedId, obj.detectionId) ||
          (obj.instanceId ? checkMatch(selectedId, obj.instanceId) : false);

        let strokeOpacity: number;
        let strokeWidth: number;

        if (isFocused) {
          strokeOpacity = 1.0 * masterOpacity;
          strokeWidth = 2;
        } else if (isConnected) {
          strokeOpacity = 0.7 * masterOpacity;
          strokeWidth = 1.5;
        } else if (hasActive || mode === 'focus') {
          strokeOpacity = 0.35 * masterOpacity;
          strokeWidth = 1.5;
        } else {
          strokeOpacity = 0.9 * masterOpacity;
          strokeWidth = 1.5;
        }

        const identityStr = obj.instanceId || obj.detectionId;
        const scorePercent =
          obj.instanceId === 'workspace_surface_001'
            ? ''
            : ` ${(obj.confidence * 100).toFixed(0)}%`;
        const labelText = `${identityStr}${scorePercent}`;

        const labelHeight = 18;
        const labelWidth = Math.max(44, labelText.length * 6.5 + 10);

        const labelX = Math.min(Math.max(2, x1), Math.max(2, imgWidth - labelWidth - 2));
        const labelY = Math.min(Math.max(2, y1), Math.max(2, imgHeight - labelHeight - 2));

        const showBoxLabel =
          masterOpacity > 0.15 &&
          (isFocused || mode === 'objects' || (mode === 'relationships' && !hasActive));

        return (
          <g
            key={obj.detectionId}
            onMouseEnter={() => onHover(obj.detectionId)}
            onMouseLeave={() => onHover(null)}
            onClick={(e) => {
              e.stopPropagation();
              onSelect(isSelected ? null : obj.detectionId);
            }}
            style={{ cursor: 'pointer' }}
          >
            <rect
              x={x1}
              y={y1}
              width={width}
              height={height}
              fill="transparent"
              pointerEvents="all"
              stroke={color}
              strokeWidth={strokeWidth}
              strokeOpacity={strokeOpacity}
            />

            {showBoxLabel && (
              <g
                transform={`translate(${labelX}, ${labelY})`}
                opacity={(isFocused || !hasActive ? 1.0 : 0.75) * masterOpacity}
              >
                <rect
                  x={0}
                  y={0}
                  width={labelWidth}
                  height={labelHeight}
                  rx={2}
                  fill={color}
                />
                <text
                  x={5}
                  y={12.5}
                  fill="#16191c"
                  fontSize="11"
                  fontFamily="var(--sans)"
                  fontWeight="500"
                  style={{ userSelect: 'none' }}
                >
                  {labelText}
                </text>
              </g>
            )}
          </g>
        );
      })}
    </svg>
  );
};
