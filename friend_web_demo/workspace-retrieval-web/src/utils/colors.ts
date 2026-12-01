/**
 * Unified Object Color Wheel Utility.
 * Single source of truth shared across SVG bounding box overlays, labels,
 * object inspector swatches, relation swatches, focus strip, and disambiguation cards.
 *
 * Every distinct object instance receives its own preset color from the wheel,
 * incrementing sequentially as new objects arrive.
 */

export const SURFACE_OBJECT_COLOR = '#82a87f';

export const OBJECT_PALETTE = [
  '#e07a6f', // coral
  '#5ab4cc', // cyan-blue
  '#d08fb5', // mauve
  '#c8a46a', // warm sand
  '#9a96d6', // periwinkle
  '#6fa3e0', // sky blue
  '#d9925a', // amber
  '#7fc4b0', // mint
  '#b8b06a', // olive gold
  '#e09bb3', // rose
  '#88b878', // leaf
  '#a88cd9', // violet
] as const;

// Persistent session-wide wheel state keyed by canonical instance ID (e.g. cup_001, bench_002)
const sessionWheelColors = new Map<string, string>();
let sessionWheelCursor = 0;

export function getPaletteColor(index: number): string {
  return OBJECT_PALETTE[Math.abs(index) % OBJECT_PALETTE.length];
}

function assignWheelColorForKey(key: string): string {
  if (key === 'workspace_surface_001' || key.includes('workspace_surface')) {
    return SURFACE_OBJECT_COLOR;
  }
  const existing = sessionWheelColors.get(key);
  if (existing) {
    return existing;
  }
  const assigned = OBJECT_PALETTE[sessionWheelCursor % OBJECT_PALETTE.length];
  sessionWheelCursor += 1;
  sessionWheelColors.set(key, assigned);
  return assigned;
}

export function resetColorWheel(): void {
  sessionWheelColors.clear();
  sessionWheelCursor = 0;
}

export function isObjectUnmapped(obj: {
  mapped?: boolean;
  projectCategory?: string | null;
  instanceId?: string;
  modelLabel?: string;
}): boolean {
  if (obj.instanceId === 'workspace_surface_001') return false;
  if (obj.mapped === false) return true;
  if (obj.projectCategory === null) return true;
  return false;
}

/**
 * Resolves a distinct wheel color for a given object/instance ID.
 */
export function getCategoryColor(
  _categoryOrLabel?: string | null,
  instanceId?: string | null,
  _mapped: boolean = true
): string {
  const key = (instanceId || _categoryOrLabel || '').trim();
  if (!key) {
    return OBJECT_PALETTE[0];
  }
  return assignWheelColorForKey(key);
}

export interface EntityColorMapping {
  colorMap: Map<string, string>;
  resolveColor: (id: string | null | undefined, fallbackIndex?: number) => string;
  isEntityMatch: (id1: string | null | undefined, id2: string | null | undefined) => boolean;
}

export interface ColorableObjectInput {
  detectionId: string;
  instanceId?: string;
  modelLabel?: string;
  projectCategory?: string | null;
  mapped?: boolean;
}

export interface ColorableNodeInput {
  id: string;
  detectionId?: string;
  isSurface?: boolean;
  categoryId?: string;
  label?: string;
}

/**
 * Computes consistent per-object wheel colors and cross-ID matching helpers
 * across detections and scene graph nodes.
 */
export function buildEntityColorMap(
  objects: ColorableObjectInput[],
  nodes?: ColorableNodeInput[]
): EntityColorMapping {
  const colorMap = new Map<string, string>();
  const idAliases = new Map<string, Set<string>>();

  const registerAlias = (a: string, b: string) => {
    if (!a || !b) return;
    if (!idAliases.has(a)) idAliases.set(a, new Set([a]));
    if (!idAliases.has(b)) idAliases.set(b, new Set([b]));
    const setA = idAliases.get(a)!;
    const setB = idAliases.get(b)!;
    for (const item of setB) setA.add(item);
    for (const item of setA) idAliases.set(item, setA);
  };

  objects.forEach((obj) => {
    const wheelKey = obj.instanceId || obj.detectionId;
    const color = assignWheelColorForKey(wheelKey);

    colorMap.set(obj.detectionId, color);
    if (obj.instanceId) {
      colorMap.set(obj.instanceId, color);
      registerAlias(obj.detectionId, obj.instanceId);
    }
  });

  if (nodes) {
    nodes.forEach((node) => {
      if (node.isSurface || node.id === 'workspace_surface_001') {
        colorMap.set(node.id, SURFACE_OBJECT_COLOR);
        return;
      }
      if (node.detectionId && colorMap.has(node.detectionId)) {
        const c = colorMap.get(node.detectionId)!;
        colorMap.set(node.id, c);
        registerAlias(node.id, node.detectionId);
      } else if (!colorMap.has(node.id)) {
        const c = assignWheelColorForKey(node.id);
        colorMap.set(node.id, c);
      }
    });
  }

  const resolveColor = (id: string | null | undefined, fallbackIndex: number = 0): string => {
    if (id && colorMap.has(id)) {
      return colorMap.get(id)!;
    }
    if (id) {
      return assignWheelColorForKey(id);
    }
    return getPaletteColor(fallbackIndex);
  };

  const isEntityMatch = (id1: string | null | undefined, id2: string | null | undefined): boolean => {
    if (!id1 || !id2) return false;
    if (id1 === id2) return true;
    const aliases = idAliases.get(id1);
    return aliases ? aliases.has(id2) : false;
  };

  return { colorMap, resolveColor, isEntityMatch };
}
