"""
Sample frames from a video at a fixed rate (Action Genome uses sparse sampling too).
Usage: python extract_frames.py <video.mp4> <out_dir> [--fps 2] [--max 40]
"""
import argparse
import os

import cv2

ap = argparse.ArgumentParser()
ap.add_argument('video')
ap.add_argument('out_dir')
ap.add_argument('--fps', type=float, default=2.0)
ap.add_argument('--max', type=int, default=40)
a = ap.parse_args()

cap = cv2.VideoCapture(a.video)
if not cap.isOpened():
    raise SystemExit('cannot open ' + a.video)
src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
step = max(1, int(round(src_fps / a.fps)))
os.makedirs(a.out_dir, exist_ok=True)
saved = 0
for idx in range(0, n, step):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if not ok:
        break
    cv2.imwrite(os.path.join(a.out_dir, '{:06d}.jpg'.format(idx)), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    saved += 1
    if saved >= a.max:
        break
print('{}: {:.1f} fps, {} frames ({:.1f} s) -> saved {} frames every {} frames to {}'.format(
    os.path.basename(a.video), src_fps, n, n / src_fps, saved, step, a.out_dir))
