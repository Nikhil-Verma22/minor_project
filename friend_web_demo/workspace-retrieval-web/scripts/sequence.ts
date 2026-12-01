/**
 * The 7-state fixed-camera desk sequence shipped in docs/demo_assets.
 * Order chosen so each state differs from the previous one by a small,
 * describable physical change (what a real workspace camera would see).
 */
export interface SequenceStep {
  id: string;
  file: string;
  change: string;
}

export const DESK_SEQUENCE: SequenceStep[] = [
  { id: 'S1', file: 'frame_1.png', change: 'initial scene: mug on book, laptop open' },
  { id: 'S2', file: 'frame_2.png', change: 'mug moved off the book to the right of the laptop' },
  { id: 'S3', file: 'Gemini_Generated_Image_e2zsme2zsme2zsme.png', change: 'book replaced by an open planner with pen' },
  { id: 'S4', file: 'Gemini_Generated_Image_mhonqvmhonqvmhon.png', change: 'laptop closed, phone placed on it' },
  { id: 'S5', file: 'Gemini_Generated_Image_rcvceurcvceurcvc.png', change: 'phone removed, mug moved onto the laptop' },
  { id: 'S6', file: 'Gemini_Generated_Image_9yjgvp9yjgvp9yjg.png', change: 'planner closed back into a book' },
  { id: 'S7', file: 'Gemini_Generated_Image_vlxqd7vlxqd7vlxq.png', change: 'book swapped for a thin notebook' },
];
