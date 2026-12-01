# Selective Scene-Graph Memory: benchmark

Sequence: 7 desk states x 5 observations = 35 frames (fixed camera; re-captures simulated with exposure drift and sensor noise).
Model: REACT++ YOLOv12n (PSG) ONNX, onnxruntime-web WASM (Node, 1 thread), split REACT++ (detector + relation head). Median forward pass: 1189 ms.

| Metric | Baseline (full SGG every frame) | Selective memory | Change |
|---|---:|---:|---:|
| REACT++ forward passes | 35 | 7 | 80% fewer |
| SGG compute time (ms) | 41479 | 2238 | 95% less |
| of which detector (ms) | 11047 | 2209 | 80% less |
| of which relation head (ms) | 30432 | 30 | 100% less |
| Relation pairs scored | 183102 | 174 | 100% fewer |
| Change-detector overhead (ms, total) | 0 | 87 | |
| Edge churn on unchanged frames | 69 | 0 | 100% less |
| Object churn on unchanged frames | 13 | 0 | 100% less |
| Edge churn on real-change frames | 45 | 25 | |
| Persistent object IDs minted | 8 | 8 | 0% fewer |
| Object pairs needing relation inference | 854 | 132 | 85% fewer |
| Mean active edges per frame | 11.9 | 14.3 | |

Update modes chosen by the memory policy: full 2, selective 5, reuse 28.
Detector misses held by memory (object-frames): 3. Flicker edges suppressed: 0.
