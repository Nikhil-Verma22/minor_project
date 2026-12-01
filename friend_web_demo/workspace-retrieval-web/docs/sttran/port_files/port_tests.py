"""
Verifies the 2026 port: every replaced compiled op is compared against a line-by-line
Python transcription of the original Cython / C++ code on random inputs.
Run: python port_tests.py
"""
import numpy as np
import torch

from lib.draw_rectangles.draw_rectangles import draw_union_boxes
from lib.fpn.box_intersections_cpu.bbox import bbox_overlaps, bbox_intersections
from fasterRCNN.lib.model.roi_layers import nms, ROIAlign, ROIPool

rng = np.random.default_rng(0)


def rand_boxes(n, size=600):
    xy = rng.uniform(0, size * 0.8, (n, 2))
    wh = rng.uniform(4, size * 0.4, (n, 2))
    return np.concatenate([xy, xy + wh], 1).astype(np.float32)


# ---- draw_union_boxes: transcription of draw_rectangles.pyx ----
def ref_draw(bp, P):
    out = np.zeros((len(bp), 2, P, P), np.float32)
    mm = lambda x: min(max(x, 0), 1)
    for n in range(len(bp)):
        x1u, y1u = min(bp[n, 0], bp[n, 4]), min(bp[n, 1], bp[n, 5])
        x2u, y2u = max(bp[n, 2], bp[n, 6]), max(bp[n, 3], bp[n, 7])
        w, h = x2u - x1u, y2u - y1u
        for i in range(2):
            x1 = (bp[n, 0 + 4 * i] - x1u) * P / w
            y1 = (bp[n, 1 + 4 * i] - y1u) * P / h
            x2 = (bp[n, 2 + 4 * i] - x1u) * P / w
            y2 = (bp[n, 3 + 4 * i] - y1u) * P / h
            for j in range(P):
                yc = mm(j + 1 - y1) * mm(y2 - j)
                for k in range(P):
                    out[n, i, j, k] = mm(k + 1 - x1) * mm(x2 - k) * yc
    return out


bp = np.concatenate([rand_boxes(40), rand_boxes(40)], 1)
d = np.abs(draw_union_boxes(bp, 27) - ref_draw(bp, 27)).max()
print('draw_union_boxes   max |diff| = {:.2e}'.format(d))
assert d < 1e-5


# ---- bbox_overlaps / intersections: transcription of bbox.pyx ----
def ref_overlaps(b, q, inter_only=False):
    out = np.zeros((len(b), len(q)))
    for k in range(len(q)):
        qa = (q[k, 2] - q[k, 0] + 1) * (q[k, 3] - q[k, 1] + 1)
        for n in range(len(b)):
            iw = min(b[n, 2], q[k, 2]) - max(b[n, 0], q[k, 0]) + 1
            if iw > 0:
                ih = min(b[n, 3], q[k, 3]) - max(b[n, 1], q[k, 1]) + 1
                if ih > 0:
                    if inter_only:
                        out[n, k] = iw * ih / qa
                    else:
                        ua = (b[n, 2] - b[n, 0] + 1) * (b[n, 3] - b[n, 1] + 1) + qa - iw * ih
                        out[n, k] = iw * ih / ua
    return out


b, q = rand_boxes(50).astype(np.float64), rand_boxes(30).astype(np.float64)
d1 = np.abs(bbox_overlaps(b, q) - ref_overlaps(b, q)).max()
d2 = np.abs(bbox_intersections(b, q) - ref_overlaps(b, q, True)).max()
print('bbox_overlaps      max |diff| = {:.2e}'.format(d1))
print('bbox_intersections max |diff| = {:.2e}'.format(d2))
assert d1 < 1e-12 and d2 < 1e-12


# ---- NMS: transcription of csrc/cpu/nms_cpu.cpp (+1 convention) ----
def ref_nms(dets, scores, thr):
    x1, y1, x2, y2 = dets.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = np.argsort(-scores, kind='stable')
    suppressed = np.zeros(len(dets), bool)
    keep = []
    for _i, i in enumerate(order):
        if suppressed[i]:
            continue
        keep.append(i)
        for j in order[_i + 1:]:
            if suppressed[j]:
                continue
            w = max(0.0, min(x2[i], x2[j]) - max(x1[i], x1[j]) + 1)
            h = max(0.0, min(y2[i], y2[j]) - max(y1[i], y1[j]) + 1)
            inter = w * h
            if inter / (areas[i] + areas[j] - inter) >= thr:
                suppressed[j] = True
    return keep


for dev in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
    for thr in (0.3, 0.4, 0.6, 0.7):
        bx = rand_boxes(300, 200)  # small canvas -> many overlaps
        sc = rng.uniform(0, 1, 300).astype(np.float32)
        got = nms(torch.tensor(bx, device=dev), torch.tensor(sc, device=dev), thr).cpu().tolist()
        ref = ref_nms(bx.astype(np.float64), sc, thr)
        assert got == ref, ('nms mismatch', dev, thr, len(got), len(ref))
    print('nms ({}): identical keep lists at thr 0.3/0.4/0.6/0.7'.format(dev))

# ---- RoIAlign / RoIPool: shape + legacy (unaligned) sanity on a ramp image ----
fm = torch.arange(64 * 64, dtype=torch.float32).view(1, 1, 64, 64)
rois = torch.tensor([[0, 8.0, 8.0, 40.0, 24.0]])
ra = ROIAlign((7, 7), 1.0, 0)(fm, rois)
rp = ROIPool((7, 7), 1.0)(fm, rois)
assert ra.shape == (1, 1, 7, 7) and rp.shape == (1, 1, 7, 7)
# unaligned RoIAlign samples bin centres starting at x1 (no -0.5 shift): first bin centre x = 8 + (32/7)/2
exp00 = (8 + (16 / 7) / 2) * 64 + (8 + (32 / 7) / 2)
print('roi_align[0,0] = {:.3f} (expected legacy unaligned {:.3f})'.format(ra[0, 0, 0, 0].item(), exp00))
assert abs(ra[0, 0, 0, 0].item() - exp00) < 1e-3
print('ALL PORT CHECKS PASSED')
