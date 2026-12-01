/**
 * Hand-labelled ground truth for the 7-state desk sequence (1264x843 px), drawn on gridded
 * copies of the images. Boxes are [x1, y1, x2, y2]. `labels` are the model labels that count
 * as that object (REACT++ PSG vocabulary, after the app's vocabulary mapping).
 * null = the object is physically not on the desk in that state.
 */
export type Box = [number, number, number, number];

export interface GtObject {
  name: string;
  labels: string[];
  boxes: (Box | null)[]; // index 0..6 = S1..S7
}

export const DESK_GT: GtObject[] = [
  {
    name: 'mug',
    labels: ['cup'],
    boxes: [
      [445, 328, 632, 517],
      [820, 480, 1010, 692],
      [820, 476, 1008, 690],
      [820, 476, 1008, 690],
      [758, 262, 922, 437],
      [758, 262, 922, 437],
      [758, 262, 922, 437],
    ],
  },
  {
    name: 'laptop',
    labels: ['laptop'],
    boxes: [
      [620, 15, 1258, 542],
      [524, 15, 1258, 528],
      [524, 15, 1255, 525],
      [524, 305, 1135, 525],
      [524, 310, 1135, 540],
      [524, 310, 1135, 540],
      [524, 310, 1135, 540],
    ],
  },
  {
    name: 'book / planner / notebook',
    labels: ['book'],
    boxes: [
      [333, 440, 750, 632],
      [333, 418, 748, 632],
      [226, 408, 780, 640],
      [226, 408, 780, 640],
      [226, 408, 780, 640],
      [335, 418, 750, 630],
      [345, 453, 753, 628],
    ],
  },
  {
    name: 'phone',
    labels: ['smartphone', 'cell phone'],
    boxes: [null, null, null, [690, 345, 957, 445], null, null, null],
  },
];

/** A predicted box localises a GT object when its centre lies inside the GT box grown by 10%. */
export function centreInside(pred: Box, gt: Box, grow = 0.1): boolean {
  const cx = (pred[0] + pred[2]) / 2;
  const cy = (pred[1] + pred[3]) / 2;
  const gw = (gt[2] - gt[0]) * grow;
  const gh = (gt[3] - gt[1]) * grow;
  return cx >= gt[0] - gw && cx <= gt[2] + gw && cy >= gt[1] - gh && cy <= gt[3] + gh;
}
