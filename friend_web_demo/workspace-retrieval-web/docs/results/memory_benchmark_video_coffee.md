# Selective Scene-Graph Memory: benchmark

Sequence: 7 desk states x 1 observations = 40 frames (fixed camera; re-captures simulated with exposure drift and sensor noise).
Model: REACT++ YOLOv12n (PSG) ONNX, onnxruntime-web WASM (Node, 1 thread), split REACT++ (detector + relation head). Median forward pass: 417 ms.

| Metric | Baseline (full SGG every frame) | Selective memory | Change |
|---|---:|---:|---:|
| REACT++ forward passes | 40 | 26 | 35% fewer |
| SGG compute time (ms) | 18249 | 8165 | 55% less |
| of which detector (ms) | 10513 | 8118 | 23% less |
| of which relation head (ms) | 7736 | 47 | 99% less |
| Relation pairs scored | 56226 | 174 | 100% fewer |
| Change-detector overhead (ms, total) | 0 | 46.3 | |
| Edge churn on unchanged frames | 57 | 45 | 21% less |
| Object churn on unchanged frames | 18 | 16 | 11% less |
| Edge churn on real-change frames | 0 | 0 | |
| Persistent object IDs minted | 5 | 5 | 0% fewer |
| Object pairs needing relation inference | 160 | 76 | 53% fewer |
| Mean active edges per frame | 5.1 | 5.5 | |

Update modes chosen by the memory policy: full 1, selective 25, reuse 14.
Detector misses held by memory (object-frames): 0. Flicker edges suppressed: 0.
