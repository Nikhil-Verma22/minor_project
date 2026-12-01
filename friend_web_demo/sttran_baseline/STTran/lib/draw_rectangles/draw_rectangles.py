# Port (2026): pure-numpy replacement for the Cython draw_rectangles.pyx (no compiler needed).
# Same math as the original: for each subject/object box, a soft mask over the pooling grid of
# the pair's union box, with per-cell coverage min(max(k+1-x1,0),1) * min(max(x2-k,0),1).
import numpy as np


def _minmax(x):
    return np.clip(x, 0.0, 1.0)


def draw_union_boxes(bbox_pairs, pooling_size, padding=0):
    """
    :param bbox_pairs: [num_pairs, 8] (subject x1,y1,x2,y2, object x1,y1,x2,y2)
    :param pooling_size: output grid size
    :return: [num_pairs, 2, pooling_size, pooling_size] float32
    """
    assert padding == 0, "Padding>0 not supported yet"
    bp = np.asarray(bbox_pairs, dtype=np.float32)
    n = bp.shape[0]
    out = np.zeros((n, 2, pooling_size, pooling_size), dtype=np.float32)
    if n == 0:
        return out
    x1u = np.minimum(bp[:, 0], bp[:, 4])
    y1u = np.minimum(bp[:, 1], bp[:, 5])
    x2u = np.maximum(bp[:, 2], bp[:, 6])
    y2u = np.maximum(bp[:, 3], bp[:, 7])
    w = (x2u - x1u).astype(np.float32)
    h = (y2u - y1u).astype(np.float32)
    grid = np.arange(pooling_size, dtype=np.float32)
    for i in range(2):
        x1 = (bp[:, 0 + 4 * i] - x1u) * pooling_size / w
        y1 = (bp[:, 1 + 4 * i] - y1u) * pooling_size / h
        x2 = (bp[:, 2 + 4 * i] - x1u) * pooling_size / w
        y2 = (bp[:, 3 + 4 * i] - y1u) * pooling_size / h
        yc = _minmax(grid[None, :] + 1 - y1[:, None]) * _minmax(y2[:, None] - grid[None, :])  # [n, P]
        xc = _minmax(grid[None, :] + 1 - x1[:, None]) * _minmax(x2[:, None] - grid[None, :])  # [n, P]
        out[:, i] = (yc[:, :, None] * xc[:, None, :]).astype(np.float32)
    return out
