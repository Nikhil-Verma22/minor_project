# Unified evaluation (Intel(R) Core(TM) Ultra 7 255H, onnxruntime-web WASM (Node), 1 thread)

## deskA (35 frames; detector 273 ms/frame [IQR 269-282], head on all pairs 782 ms [720-901])

| Config | Runs | Model s | Det s | Head s | Pairs | Rel churn (static / all) | Obj churn (static / all) | Retrieval | Leave: present / last-seen / same ID | Small: caught / static runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 full regeneration | 35 | 52.71 | 14.64 | 38.073 | 183102 | 69 / 114 | 13 / 27 | 67.9% (95/140) | - | - |
| C1 split only (confident pairs) | 35 | 14.95 | 14.64 | 0.315 | 1340 | 69 / 114 | 13 / 27 | 67.9% (95/140) | - | - |
| C2 split + smoothing filter | 35 | 14.96 | 14.64 | 0.321 | 1340 | 40 / 46 | 13 / 13 | 67.9% (95/140) | - | - |
| C3 change gating only | 7 | 2.42 | 2.33 | 0.093 | 314 | 0 / 39 | 0 / 14 | 67.9% (95/140) | - | - |
| C4 full method | 7 | 2.39 | 2.33 | 0.064 | 174 | 0 / 25 | 0 / 8 | 71.4% (100/140) | - | - |
| C5 full method + small-object trigger | 7 | 2.39 | 2.33 | 0.063 | 174 | 0 / 25 | 0 / 8 | 71.4% (100/140) | - | - |
| sweep reuseBelow=0.25% | 7 | 2.39 | 2.33 | 0.061 | 174 | 0 / 25 | 0 / 8 | 71.4% (100/140) | - | - |
| sweep reuseBelow=0.5% | 7 | 2.39 | 2.33 | 0.062 | 174 | 0 / 25 | 0 / 8 | 71.4% (100/140) | - | - |
| sweep reuseBelow=2% | 7 | 2.39 | 2.33 | 0.063 | 174 | 0 / 25 | 0 / 8 | 71.4% (100/140) | - | - |
| sweep reuseBelow=4% | 7 | 2.38 | 2.33 | 0.053 | 174 | 0 / 25 | 0 / 8 | 71.4% (100/140) | - | - |
| sweep minRegionCells=2 | 7 | 2.39 | 2.33 | 0.061 | 174 | 0 / 25 | 0 / 8 | 71.4% (100/140) | - | - |
| sweep minRegionCells=4 | 7 | 2.39 | 2.33 | 0.059 | 174 | 0 / 25 | 0 / 8 | 71.4% (100/140) | - | - |
| sweep minRegionCells=6 | 7 | 2.39 | 2.33 | 0.063 | 174 | 0 / 25 | 0 / 8 | 71.4% (100/140) | - | - |
| sweep dirtyCoverage=0.1 | 7 | 2.4 | 2.33 | 0.074 | 226 | 0 / 30 | 0 / 10 | 67.9% (95/140) | - | - |
| sweep dirtyCoverage=0.5 | 7 | 2.38 | 2.33 | 0.058 | 150 | 0 / 21 | 0 / 6 | 71.4% (100/140) | - | - |

## deskB (7 frames; detector 822 ms/frame [IQR 808-1179], head on all pairs 3144 ms [2085-3627])

| Config | Runs | Model s | Det s | Head s | Pairs | Rel churn (static / all) | Obj churn (static / all) | Retrieval | Leave: present / last-seen / same ID | Small: caught / static runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 full regeneration | 7 | 27.41 | 6.75 | 20.656 | 37266 | 0 / 39 | 0 / 14 | 67.9% (19/28) | - | - |
| C1 split only (confident pairs) | 7 | 6.93 | 6.75 | 0.179 | 314 | 0 / 39 | 0 / 14 | 67.9% (19/28) | - | - |
| C2 split + smoothing filter | 7 | 6.92 | 6.75 | 0.17 | 314 | 0 / 17 | 0 / 6 | 64.3% (18/28) | - | - |
| C3 change gating only | 7 | 6.93 | 6.75 | 0.18 | 314 | 0 / 39 | 0 / 14 | 67.9% (19/28) | - | - |
| C4 full method | 7 | 6.86 | 6.75 | 0.112 | 174 | 0 / 25 | 0 / 8 | 71.4% (20/28) | - | - |
| C5 full method + small-object trigger | 7 | 6.86 | 6.75 | 0.109 | 174 | 0 / 25 | 0 / 8 | 71.4% (20/28) | - | - |

## video_overhead (32 frames; detector 304 ms/frame [IQR 293-810], head on all pairs 1901 ms [1541-3854])

| Config | Runs | Model s | Det s | Head s | Pairs | Rel churn (static / all) | Obj churn (static / all) | Retrieval | Leave: present / last-seen / same ID | Small: caught / static runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 full regeneration | 32 | 113.13 | 16.29 | 96.841 | 316800 | 0 / 25 | 0 / 23 | - | - | - |
| C1 split only (confident pairs) | 32 | 16.53 | 16.29 | 0.241 | 604 | 0 / 25 | 0 / 23 | - | - | - |
| C2 split + smoothing filter | 32 | 16.52 | 16.29 | 0.231 | 604 | 0 / 8 | 0 / 9 | - | - | - |
| C3 change gating only | 10 | 4.04 | 3.99 | 0.054 | 170 | 0 / 5 | 0 / 9 | - | - | - |
| C4 full method | 10 | 4.04 | 3.99 | 0.046 | 104 | 0 / 5 | 0 / 9 | - | - | - |
| C5 full method + small-object trigger | 21 | 9.62 | 9.56 | 0.063 | 150 | 0 / 9 | 0 / 13 | - | - | - |
| sweep reuseBelow=0.25% | 26 | 12.14 | 12.07 | 0.079 | 176 | 0 / 9 | 0 / 13 | - | - | - |
| sweep reuseBelow=0.5% | 20 | 10.64 | 10.58 | 0.061 | 144 | 0 / 9 | 0 / 11 | - | - | - |
| sweep reuseBelow=2% | 4 | 1.76 | 1.75 | 0.015 | 46 | 0 / 1 | 0 / 3 | - | - | - |
| sweep reuseBelow=4% | 1 | 0.87 | 0.85 | 0.016 | 20 | 0 / 0 | 0 / 0 | - | - | - |
| sweep minRegionCells=2 | 26 | 12.27 | 12.19 | 0.081 | 176 | 0 / 9 | 0 / 13 | - | - | - |
| sweep minRegionCells=4 | 17 | 7.73 | 7.67 | 0.054 | 130 | 0 / 9 | 0 / 11 | - | - | - |
| sweep minRegionCells=6 | 11 | 5.13 | 5.09 | 0.045 | 106 | 0 / 7 | 0 / 9 | - | - | - |
| sweep dirtyCoverage=0.1 | 10 | 4.04 | 3.99 | 0.051 | 120 | 0 / 5 | 0 / 9 | - | - | - |
| sweep dirtyCoverage=0.5 | 10 | 4.03 | 3.99 | 0.037 | 72 | 0 / 5 | 0 / 9 | - | - | - |

## video_coffee (40 frames; detector 280 ms/frame [IQR 271-288], head on all pairs 210 ms [169-244])

| Config | Runs | Model s | Det s | Head s | Pairs | Rel churn (static / all) | Obj churn (static / all) | Retrieval | Leave: present / last-seen / same ID | Small: caught / static runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 full regeneration | 40 | 19.54 | 11.26 | 8.275 | 56226 | 0 / 57 | 0 / 18 | - | - | - |
| C1 split only (confident pairs) | 40 | 11.38 | 11.26 | 0.121 | 590 | 0 / 57 | 0 / 18 | - | - | - |
| C2 split + smoothing filter | 40 | 11.38 | 11.26 | 0.118 | 590 | 0 / 37 | 0 / 16 | - | - | - |
| C3 change gating only | 26 | 7.53 | 7.46 | 0.076 | 390 | 0 / 47 | 0 / 16 | - | - | - |
| C4 full method | 26 | 7.5 | 7.46 | 0.043 | 174 | 0 / 45 | 0 / 16 | - | - | - |
| C5 full method + small-object trigger | 29 | 8.32 | 8.28 | 0.042 | 182 | 0 / 45 | 0 / 16 | - | - | - |

## composite_leave (13 frames; detector 298 ms/frame [IQR 294-305], head on all pairs 886 ms [859-965])

| Config | Runs | Model s | Det s | Head s | Pairs | Rel churn (static / all) | Obj churn (static / all) | Retrieval | Leave: present / last-seen / same ID | Small: caught / static runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 full regeneration | 13 | 15.51 | 3.9 | 11.611 | 71944 | 22 / 33 | 7 / 13 | - | 13/13 / 5/5 / 4/4 | - |
| C1 split only (confident pairs) | 13 | 3.97 | 3.9 | 0.073 | 364 | 22 / 33 | 7 / 13 | - | 13/13 / 5/5 / 4/4 | - |
| C2 split + smoothing filter | 13 | 3.96 | 3.9 | 0.066 | 364 | 12 / 15 | 4 / 5 | - | 11/13 / 5/5 / 3/4 | - |
| C3 change gating only | 3 | 0.91 | 0.89 | 0.018 | 104 | 0 / 6 | 0 / 4 | - | 13/13 / 5/5 / 4/4 | - |
| C4 full method | 3 | 0.9 | 0.89 | 0.012 | 54 | 0 / 4 | 0 / 2 | - | 13/13 / 5/5 / 4/4 | - |
| C5 full method + small-object trigger | 3 | 0.9 | 0.89 | 0.013 | 54 | 0 / 4 | 0 / 2 | - | 13/13 / 5/5 / 4/4 | - |

## composite_small (16 frames; detector 273 ms/frame [IQR 269-282], head on all pairs 714 ms [695-752])

| Config | Runs | Model s | Det s | Head s | Pairs | Rel churn (static / all) | Obj churn (static / all) | Retrieval | Leave: present / last-seen / same ID | Small: caught / static runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 full regeneration | 16 | 16.11 | 4.43 | 11.681 | 81008 | 22 / 38 | 7 / 11 | - | - | 3/3 / 12/12 |
| C1 split only (confident pairs) | 16 | 4.55 | 4.43 | 0.117 | 744 | 22 / 38 | 7 / 11 | - | - | 3/3 / 12/12 |
| C2 split + smoothing filter | 16 | 4.55 | 4.43 | 0.115 | 744 | 4 / 4 | 1 / 1 | - | - | 3/3 / 12/12 |
| C3 change gating only | 1 | 0.28 | 0.27 | 0.008 | 56 | 0 / 0 | 0 / 0 | - | - | 0/3 / 0/12 |
| C4 full method | 1 | 0.28 | 0.27 | 0.008 | 56 | 0 / 0 | 0 / 0 | - | - | 0/3 / 0/12 |
| C5 full method + small-object trigger | 3 | 0.84 | 0.83 | 0.008 | 56 | 0 / 0 | 0 / 0 | - | - | 2/3 / 0/12 |
