# Selective Scene-Graph Memory: benchmark

Sequence: 7 desk states x 1 observations = 32 frames (fixed camera; re-captures simulated with exposure drift and sensor noise).
Model: REACT++ YOLOv12n (PSG) ONNX, onnxruntime-web WASM (Node, 1 thread), split REACT++ (detector + relation head). Median forward pass: 1672 ms.

| Metric | Baseline (full SGG every frame) | Selective memory | Change |
|---|---:|---:|---:|
| REACT++ forward passes | 32 | 10 | 69% fewer |
| SGG compute time (ms) | 60408 | 2719 | 95% less |
| of which detector (ms) | 9664 | 2697 | 72% less |
| of which relation head (ms) | 50744 | 22 | 100% less |
| Relation pairs scored | 316800 | 104 | 100% fewer |
| Change-detector overhead (ms, total) | 0 | 47.3 | |
| Edge churn on unchanged frames | 25 | 5 | 80% less |
| Object churn on unchanged frames | 23 | 9 | 61% less |
| Edge churn on real-change frames | 0 | 0 | |
| Persistent object IDs minted | 6 | 6 | 0% fewer |
| Object pairs needing relation inference | 604 | 104 | 83% fewer |
| Mean active edges per frame | 5.6 | 5.9 | |

Update modes chosen by the memory policy: full 1, selective 9, reuse 22.
Detector misses held by memory (object-frames): 2. Flicker edges suppressed: 0.
