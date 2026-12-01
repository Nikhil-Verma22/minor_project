# Selective Scene-Graph Memory: benchmark

Sequence: 7 desk states x 1 observations = 7 frames (fixed camera; re-captures simulated with exposure drift and sensor noise).
Model: REACT++ YOLOv12n (PSG) ONNX, onnxruntime-web WASM (Node, 1 thread), split REACT++ (detector + relation head). Median forward pass: 1045 ms.

| Metric | Baseline (full SGG every frame) | Selective memory | Change |
|---|---:|---:|---:|
| REACT++ forward passes | 7 | 7 | 0% fewer |
| SGG compute time (ms) | 8085 | 2215 | 73% less |
| of which detector (ms) | 2189 | 2187 | 0% less |
| of which relation head (ms) | 5896 | 29 | 100% less |
| Relation pairs scored | 37266 | 174 | 100% fewer |
| Change-detector overhead (ms, total) | 0 | 23.5 | |
| Edge churn on unchanged frames | 0 | 0 | 0% less |
| Object churn on unchanged frames | 0 | 0 | 0% less |
| Edge churn on real-change frames | 39 | 25 | |
| Persistent object IDs minted | 8 | 8 | 0% fewer |
| Object pairs needing relation inference | 208 | 132 | 37% fewer |
| Mean active edges per frame | 12.9 | 14.3 | |

Update modes chosen by the memory policy: full 2, selective 5, reuse 0.
Detector misses held by memory (object-frames): 3. Flicker edges suppressed: 0.
