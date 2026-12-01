"""
Builds the image figures for the comprehensive report from the benchmark / STTran JSON outputs.
Run with the STTran venv (has OpenCV + numpy):
  D:\\sttran\\venv\\Scripts\\python.exe scripts\\figures\\make_report_figures.py
Writes PNGs/SVGs into docs/report/figures/.
"""
import json
import os

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.join(ROOT, 'docs', 'report', 'figures')
os.makedirs(OUT, exist_ok=True)
STTRAN_FRAMES = r'D:\sttran\frames'
FONT = cv2.FONT_HERSHEY_SIMPLEX

MODE_BGR = {'full': (184, 127, 79), 'selective': (46, 154, 201), 'reuse': (104, 154, 79)}
STATUS_BGR = {'stable': (190, 190, 190), 'updated': (46, 154, 201), 'new': (184, 127, 79), 'held': (104, 154, 79)}


def load(p):
    with open(p, encoding='utf-8') as fh:
        return json.load(fh)


def label(img, text, org, scale=0.55, color=(255, 255, 255), bg=(30, 30, 30), thick=1):
    (w, h), base = cv2.getTextSize(text, FONT, scale, thick)
    x, y = org
    cv2.rectangle(img, (x - 3, y - h - 5), (x + w + 3, y + base + 1), bg, -1)
    cv2.putText(img, text, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def overlay_cells(img, cells, cols=32, rows=24, color=(46, 154, 201), alpha=0.42):
    h, w = img.shape[:2]
    ov = img.copy()
    for i, c in enumerate(cells):
        if not c:
            continue
        r, k = divmod(i, cols)
        x0, x1 = int(k * w / cols), int((k + 1) * w / cols)
        y0, y1 = int(r * h / rows), int((r + 1) * h / rows)
        cv2.rectangle(ov, (x0, y0), (x1, y1), color, -1)
    out = cv2.addWeighted(ov, alpha, img, 1 - alpha, 0)
    for i, c in enumerate(cells):
        if not c:
            continue
        r, k = divmod(i, cols)
        cv2.rectangle(out, (int(k * w / cols), int(r * h / rows)), (int((k + 1) * w / cols), int((r + 1) * h / rows)), color, 1)
    return out


def grid(panels, cols, pad=8, bg=255):
    h = max(p.shape[0] for p in panels)
    w = max(p.shape[1] for p in panels)
    rows = (len(panels) + cols - 1) // cols
    canvas = np.full((rows * (h + pad) + pad, cols * (w + pad) + pad, 3), bg, np.uint8)
    for i, p in enumerate(panels):
        r, c = divmod(i, cols)
        y, x = pad + r * (h + pad), pad + c * (w + pad)
        canvas[y:y + p.shape[0], x:x + p.shape[1]] = p
    return canvas


def fit(img, w):
    return cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- 1. change maps (desk sequence)
def fig_change_maps():
    maps = load(os.path.join(ROOT, 'docs', 'results', 'change_maps_desk.json'))
    panels = []
    for m in maps:
        img = cv2.imread(os.path.join(ROOT, 'docs', 'demo_assets', m['file']))
        img = overlay_cells(img, m['cells'], m['cols'], m['rows'])
        img = fit(img, 520)
        label(img, '{} -> {}'.format(m['from'], m['to']), (10, 30), 0.85, thick=2)
        tag = '{:.1f}% changed  {}'.format(m['rawChangedRatio'] * 100, m['mode'].upper())
        label(img, tag, (10, 68), 0.85, (255, 255, 255), MODE_BGR[m['mode']], 2)
        label(img, m['change'][:58], (10, img.shape[0] - 12), 0.45)
        panels.append(img)
    cv2.imwrite(os.path.join(OUT, 'fig_change_maps.png'), grid(panels, 4))
    print('fig_change_maps.png')


# ---------------------------------------------------------------- 2. memory on real video
def fig_video_memory(name, frames_dir, picks):
    r = load(os.path.join(ROOT, 'docs', 'results', 'memory_benchmark_video_{}.json'.format(name)))
    mem = r['perFrame']['memory']
    files = sorted(f for f in os.listdir(frames_dir) if f.endswith('.jpg'))
    panels = []
    for idx in picks:
        f = mem[idx]
        img = cv2.imread(os.path.join(frames_dir, files[idx]))
        if f.get('changeCells'):
            img = overlay_cells(img, f['changeCells'])
        for o in f.get('objectsDetail') or []:
            if not o['bbox']:
                continue
            x1, y1, x2, y2 = [int(v) for v in o['bbox']]
            col = STATUS_BGR.get(o['status'], (200, 200, 200))
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 3)
            label(img, '{} [{}]'.format(o['label'], o['status']), (x1 + 6, max(30, y1 + 30)), 0.9, (20, 20, 20), col, 2)
        img = fit(img, 600)
        model = 'model skipped' if f['mode'] == 'reuse' else 'model {:.0f} ms, {} pairs'.format(f['sggMs'], f['pairsScored'])
        label(img, 'frame {}  {}  {:.2f}% vs reference'.format(idx + 1, f['mode'].upper(), f['changedPct']), (10, 26), 0.6, (255, 255, 255), MODE_BGR[f['mode']])
        label(img, model, (10, 54), 0.55)
        panels.append(img)
    out = 'fig_video_memory_{}.png'.format(name)
    cv2.imwrite(os.path.join(OUT, out), grid(panels, 2))
    print(out)


# ---------------------------------------------------------------- 3. STTran annotated frames
def fig_sttran(specs, out):
    panels = []
    for clip, frame, caption in specs:
        res = load(r'D:\sttran\results_{}.json'.format(clip))
        fr = next(x for x in res['results'] if x['frame'] == frame)
        img = cv2.imread(os.path.join(STTRAN_FRAMES, clip, frame))
        shown = {}
        for rel in fr['relations']:
            if rel['score'] < 0.5 or rel['object'] in ('floor',):
                continue
            key = (rel['object'], tuple(rel['object_box']))
            shown.setdefault(key, []).append(rel)
        for (obj, box), rels in list(shown.items())[:4]:
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(img, (x1, y1), (x2, y2), (79, 154, 104), 3)
            verbs = sorted(rels, key=lambda r: -r['score'])[:2]
            label(img, '{}: {}'.format(obj, ', '.join(v['predicate'] for v in verbs)), (x1 + 6, max(34, y1 + 34)), 1.05, (255, 255, 255), (79, 120, 60), 2)
        if not fr['relations']:
            label(img, 'no person detected -> STTran outputs nothing', (24, 120), 1.3, (255, 255, 255), (40, 40, 160), 2)
        img = fit(img, 600)
        label(img, '{}  {}'.format(clip, frame), (10, 26), 0.6)
        label(img, caption, (10, img.shape[0] - 14), 0.5)
        panels.append(img)
    cv2.imwrite(os.path.join(OUT, out), grid(panels, 2))
    print(out)


# ---------------------------------------------------------------- 4. per-frame timing chart (SVG)
def fig_timing_svg(name, clip='real overhead-desk clip'):
    r = load(os.path.join(ROOT, 'docs', 'results', 'memory_benchmark_video_{}.json'.format(name)))
    base, mem = r['perFrame']['baseline'], r['perFrame']['memory']
    n = len(base)
    W, H, L, T, B = 760, 230, 46, 40, 34
    pw, ph = W - L - 12, H - T - B
    ymax = max(b['detMs'] + b['relMs'] for b in base[1:]) * 1.08
    slot = pw / n
    bw = slot * 0.38
    y = lambda v: T + ph - v / ymax * ph
    s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {} {}" font-family="Segoe UI, Arial, sans-serif">'.format(W, H),
         '<rect width="{}" height="{}" fill="#fff"/>'.format(W, H)]
    step = 500 if ymax > 2000 else 200
    v = 0
    while v <= ymax:
        s.append('<line x1="{}" x2="{}" y1="{:.1f}" y2="{:.1f}" stroke="#e6e6e6"/>'.format(L, W - 12, y(v), y(v)))
        s.append('<text x="{}" y="{:.1f}" font-size="9" text-anchor="end" fill="#666">{}</text>'.format(L - 4, y(v) + 3, v))
        v += step
    for i in range(n):
        b, m = base[i], mem[i]
        x0 = L + i * slot + slot / 2 - bw - 0.5
        s.append('<rect x="{:.1f}" y="{:.1f}" width="{:.1f}" height="{:.1f}" fill="#b7c0c9"/>'.format(x0, y(b['detMs']), bw, T + ph - y(b['detMs'])))
        s.append('<rect x="{:.1f}" y="{:.1f}" width="{:.1f}" height="{:.1f}" fill="#7d8894"/>'.format(x0, y(b['detMs'] + b['relMs']), bw, y(b['detMs']) - y(b['detMs'] + b['relMs'])))
        x1 = L + i * slot + slot / 2 + 0.5
        if m['mode'] != 'reuse':
            s.append('<rect x="{:.1f}" y="{:.1f}" width="{:.1f}" height="{:.1f}" fill="#5fae7d"/>'.format(x1, y(m['detMs']), bw, T + ph - y(m['detMs'])))
            s.append('<rect x="{:.1f}" y="{:.1f}" width="{:.1f}" height="{:.1f}" fill="#1f6b3f"/>'.format(x1, y(m['detMs'] + m['relMs']), bw, max(0.8, y(m['detMs']) - y(m['detMs'] + m['relMs']))))
        col = {'full': '#4f7fb8', 'selective': '#c99a2e', 'reuse': '#4f9a68'}[m['mode']]
        s.append('<rect x="{:.1f}" y="{}" width="{:.1f}" height="8" rx="1.5" fill="{}"/>'.format(L + i * slot + 0.6, T - 14, slot - 1.2, col))
    s.append('<line x1="{}" x2="{}" y1="{}" y2="{}" stroke="#333"/>'.format(L, W - 12, T + ph, T + ph))
    s.append('<text x="{}" y="{}" font-size="9" text-anchor="middle" fill="#555">frame of the {} (2 fps); top strip = memory update mode</text>'.format(L + pw / 2, H - 8, clip))
    s.append('<text transform="translate(12 {}) rotate(-90)" font-size="9" text-anchor="middle" fill="#555">model time per frame (ms, CPU)</text>'.format(T + ph / 2))
    leg = [('#b7c0c9', 'baseline detector'), ('#7d8894', 'baseline relation head (all pairs)'), ('#5fae7d', 'memory: detector'), ('#1f6b3f', 'memory: relation head (changed pairs)'),
           ('#4f7fb8', 'full'), ('#c99a2e', 'selective'), ('#4f9a68', 'reuse')]
    lx = L
    for c, t in leg:
        s.append('<rect x="{}" y="6" width="9" height="9" fill="{}"/><text x="{}" y="14" font-size="9" fill="#333">{}</text>'.format(lx, c, lx + 12, t))
        lx += 20 + len(t) * 4.6
    s.append('</svg>')
    out = 'fig_timing_{}.svg'.format(name)
    with open(os.path.join(OUT, out), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(s))
    print(out)


if __name__ == '__main__':
    fig_change_maps()
    phone = os.path.join(STTRAN_FRAMES, 'phone')
    if os.path.exists(os.path.join(ROOT, 'docs', 'results', 'memory_benchmark_video_phone.json')):
        r = load(os.path.join(ROOT, 'docs', 'results', 'memory_benchmark_video_phone.json'))
        modes = [f['mode'] for f in r['perFrame']['memory']]
        sel = [i for i, m in enumerate(modes) if m == 'selective']
        reuse = [i for i, m in enumerate(modes) if m == 'reuse']
        picks = [0, reuse[len(reuse) // 2] if reuse else 1] + sel[:2]
        fig_video_memory('phone', phone, picks)
        fig_timing_svg('phone')
    if os.path.exists(os.path.join(ROOT, 'docs', 'results', 'memory_benchmark_video_coffee.json')):
        fig_timing_svg('coffee', 'real coffee close-up clip')
    fig_sttran([('coffee', '000216.jpg', 'typing: touching + looking at laptop'),
                ('coffee', '000384.jpg', 'mug lifted out of view'),
                ('coffee', '000456.jpg', 'mug brought back: holding cup'),
                ('phone', '000270.jpg', 'overhead desk: phone in front, sitting on chair')], 'fig_sttran_frames.png')
