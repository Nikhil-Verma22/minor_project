"""
Turns run_frames.py output into an SVG figure: frame thumbnails on top, and a timeline of
STTran's person->object relations underneath (one row per relation, a cell per frame,
opacity = score). Usage:
  python make_timeline_svg.py result.json frames_dir out.svg [--min 0.5] [--rows 10] [--title "..."]
"""
import argparse
import base64
import json
import os

import cv2

ap = argparse.ArgumentParser()
ap.add_argument('result')
ap.add_argument('frames')
ap.add_argument('out')
ap.add_argument('--min', type=float, default=0.5)
ap.add_argument('--rows', type=int, default=10)
ap.add_argument('--thumbs', type=int, default=6)
ap.add_argument('--title', default='')
a = ap.parse_args()

res = json.load(open(a.result))
frames = res['results']
n = len(frames)

# relation rows: best score per frame for each (predicate, object)
rows = {}
for fi, fr in enumerate(frames):
    for r in fr['relations']:
        if r['score'] < a.min:
            continue
        key = (r['predicate'], r['object'])
        rows.setdefault(key, [0.0] * n)
        rows[key][fi] = max(rows[key][fi], r['score'])
# rank: prefer contacting/attention verbs that change over time, then coverage
BACKGROUND = {'floor', 'table', 'chair', 'doorway', 'window'}  # scene context, less informative


SPATIAL = {'above', 'beneath', 'in_front_of', 'behind', 'on_the_side_of', 'in'}


def rank(item):
    (pred, obj), s = item
    cov = sum(1 for v in s if v > 0)
    # actions (contacting / attention) before spatial layout, foreground objects before scene context
    return (obj in BACKGROUND, pred in SPATIAL, -max(s), -cov)


# keep every object's best rows first so rare but meaningful events (e.g. holding a cup) are not crowded out
ranked = sorted(rows.items(), key=rank)
ordered, seen_obj = [], set()
for item in ranked:
    if item[0][1] not in seen_obj:
        ordered.append(item)
        seen_obj.add(item[0][1])
for item in ranked:
    if len(ordered) >= a.rows:
        break
    if item not in ordered:
        ordered.append(item)
ordered = ordered[: a.rows]

W = 900
left = 210
cell = (W - left - 10) / n
thumb_w = (W - 20) / a.thumbs
thumb_h = thumb_w * 9 / 16
top = 30 + thumb_h + 30
H = int(top + len(ordered) * 18 + 40)

def thumb(idx):
    im = cv2.imread(os.path.join(a.frames, frames[idx]['frame']))
    im = cv2.resize(im, (int(thumb_w * 2), int(thumb_h * 2)))
    ok, buf = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf).decode()

svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {} {}" font-family="Segoe UI, Arial, sans-serif">'.format(W, H),
       '<rect width="{}" height="{}" fill="#fff"/>'.format(W, H),
       '<text x="10" y="18" font-size="13" font-weight="600" fill="#1d2329">{}</text>'.format(a.title or res['model'])]
picks = [round(i * (n - 1) / (a.thumbs - 1)) for i in range(a.thumbs)]
for k, idx in enumerate(picks):
    x = 10 + k * thumb_w
    svg.append('<image x="{:.1f}" y="28" width="{:.1f}" height="{:.1f}" href="data:image/jpeg;base64,{}"/>'.format(x + 2, thumb_w - 4, thumb_h, thumb(idx)))
    svg.append('<text x="{:.1f}" y="{:.1f}" font-size="9" fill="#5b6570">frame {}</text>'.format(x + 4, 28 + thumb_h + 11, idx + 1))
    # tick linking thumbnail to timeline column
    cx = left + (idx + 0.5) * cell
    svg.append('<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#c9cfd5" stroke-dasharray="2 2"/>'.format(x + thumb_w / 2, 28 + thumb_h + 14, cx, top - 4))
for r, ((pred, obj), s) in enumerate(ordered):
    y = top + r * 18
    svg.append('<text x="{}" y="{:.1f}" font-size="10" text-anchor="end" fill="#1d2329">person <tspan fill="#8a6614">{}</tspan> {}</text>'.format(left - 6, y + 11, pred.replace('_', ' '), obj))
    svg.append('<rect x="{}" y="{}" width="{:.1f}" height="13" fill="#f3f5f7"/>'.format(left, y + 1, n * cell))
    for i, v in enumerate(s):
        if v > 0:
            svg.append('<rect x="{:.1f}" y="{}" width="{:.1f}" height="13" fill="#2f8a57" fill-opacity="{:.2f}"/>'.format(left + i * cell + 0.5, y + 1, cell - 1, 0.25 + 0.75 * v))
svg.append('<text x="{}" y="{}" font-size="9" fill="#5b6570">frames 1 to {} (2 fps) - cell opacity = STTran score; empty = relation not predicted</text>'.format(left, H - 12, n))
svg.append('</svg>')
open(a.out, 'w', encoding='utf-8').write('\n'.join(svg))
print('wrote', a.out, 'rows:', len(ordered))
