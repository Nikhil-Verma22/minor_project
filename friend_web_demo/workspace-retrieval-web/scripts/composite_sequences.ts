/**
 * Composite test sequences built from the real desk photos (disclosed as composites in the report).
 *
 *  leave:  S4 (mug at the right) -> S4 with the mug removed (mug area copied from S5, where that spot
 *          is empty table and the closed laptop is in the same place) -> S4 again (mug returns).
 *  small:  S1 with a synthetic key-sized object (40x15 px, dark grey) on the empty table, which then
 *          slides 60 px. Each move changes well under 1% of the image.
 * Every observation after the first of a state is a noisy re-capture, as in run A.
 */
import path from 'path';
import { loadImage, simulateRecapture, RGBAImage } from './lib/nodeImage';
import { DESK_SEQUENCE } from './sequence';
import { Box } from './retrieval_gt';

const deskImg = (i: number) => loadImage(path.resolve('docs/demo_assets', DESK_SEQUENCE[i].file));

function pasteRegion(dst: RGBAImage, src: RGBAImage, box: Box): RGBAImage {
  const out = { width: dst.width, height: dst.height, data: new Uint8Array(dst.data) };
  for (let y = box[1]; y < box[3]; y++)
    for (let x = box[0]; x < box[2]; x++) {
      const i = (y * dst.width + x) * 4;
      out.data[i] = src.data[i];
      out.data[i + 1] = src.data[i + 1];
      out.data[i + 2] = src.data[i + 2];
    }
  return out;
}

function drawRect(img: RGBAImage, box: Box, rgb: [number, number, number]): RGBAImage {
  const out = { width: img.width, height: img.height, data: new Uint8Array(img.data) };
  for (let y = box[1]; y < box[3]; y++)
    for (let x = box[0]; x < box[2]; x++) {
      const i = (y * img.width + x) * 4;
      out.data[i] = rgb[0];
      out.data[i + 1] = rgb[1];
      out.data[i + 2] = rgb[2];
    }
  return out;
}

export interface CompositeFrame {
  index: number;
  label: string;
  isEvent: boolean;
  img: RGBAImage;
  /** ground truth for the leave sequence: mug box, or null when the mug is not on the desk */
  mugBox?: Box | null;
  /** ground truth for the small sequence: true on the first frame after the object moved */
  smallMove?: boolean;
}

export const MUG_BOX_S4: Box = [820, 476, 1008, 690];

export function leaveSequence(): CompositeFrame[] {
  const s4 = deskImg(3);
  const s5 = deskImg(4);
  const noMug = pasteRegion(s4, s5, [800, 460, 1030, 705]);
  const plan: { img: RGBAImage; label: string; mug: Box | null; n: number }[] = [
    { img: s4, label: 'mug on desk', mug: MUG_BOX_S4, n: 4 },
    { img: noMug, label: 'mug taken away', mug: null, n: 5 },
    { img: s4, label: 'mug returned', mug: MUG_BOX_S4, n: 4 },
  ];
  const out: CompositeFrame[] = [];
  plan.forEach((p, pi) => {
    for (let k = 0; k < p.n; k++)
      out.push({ index: out.length + 1, label: p.label, isEvent: k === 0, img: k === 0 ? p.img : simulateRecapture(p.img, 7000 + pi * 31 + k), mugBox: p.mug });
  });
  return out;
}

export function smallObjectSequence(): CompositeFrame[] {
  const s1 = deskImg(0);
  const keyAt = (x: number, y: number) => drawRect(s1, [x, y, x + 40, y + 15], [45, 45, 52]);
  const positions: [number, number][] = [[860, 640], [920, 640], [980, 640], [980, 700]];
  const out: CompositeFrame[] = [];
  positions.forEach((p, pi) => {
    const img = keyAt(p[0], p[1]);
    for (let k = 0; k < 4; k++)
      out.push({ index: out.length + 1, label: `key at ${p[0]},${p[1]}`, isEvent: k === 0, img: k === 0 ? img : simulateRecapture(img, 8000 + pi * 29 + k), smallMove: k === 0 && pi > 0 });
  });
  return out;
}
