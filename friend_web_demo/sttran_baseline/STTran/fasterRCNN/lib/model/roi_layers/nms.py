# Port (2026): replaces the Linux/CUDA-only maskrcnn-benchmark `_C.nms` with torchvision.
# The original kernel uses the legacy "+1 pixel" box convention
# (area = (x2 - x1 + 1) * (y2 - y1 + 1), intersection width = min(x2) - max(x1) + 1).
# Shifting x2/y2 by +1 before torchvision's NMS reproduces that convention exactly.
import torch
from torchvision.ops import nms as _tv_nms


def nms(boxes, scores, threshold):
    b = boxes.detach().clone().float()
    b[:, 2:4] += 1.0
    return _tv_nms(b, scores.detach().float(), float(threshold))
