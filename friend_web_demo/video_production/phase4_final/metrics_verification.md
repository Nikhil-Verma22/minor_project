# Metrics Verification & Discrepancy Resolution

**Project:** Selective Scene-Graph Memory (`D:\Minor\friend_web_demo\workspace-retrieval-web`)  
**Verification Sources:**
- Application source: [MemoryPanel.tsx](file:///D:/Minor/friend_web_demo/workspace-retrieval-web/src/components/MemoryPanel.tsx), [pipelineOrchestrator.ts](file:///D:/Minor/friend_web_demo/workspace-retrieval-web/src/pipeline/pipelineOrchestrator.ts), [demoSequence.ts](file:///D:/Minor/friend_web_demo/workspace-retrieval-web/src/utils/demoSequence.ts)
- Phase 2 headless WebGPU probes (`task-12856`, `task-12867`, `task-12881`)
- Phase 3 CursorCam raw recordings: [selective_memory_main.mp4](file:///D:/Minor/friend_web_demo/video_production/raw/selective_memory_main.mp4) and [selective_memory_baseline.mp4](file:///D:/Minor/friend_web_demo/video_production/raw/selective_memory_baseline.mp4)

---

## 1. Resolution of `model time saved` Discrepancy (`7.3 s` vs. `3.0–3.2 s`)

### Why the two runs displayed different numbers

Inspection of [MemoryPanel.tsx](file:///D:/Minor/friend_web_demo/workspace-retrieval-web/src/components/MemoryPanel.tsx#L60-L71) and [pipelineOrchestrator.ts](file:///D:/Minor/friend_web_demo/workspace-retrieval-web/src/pipeline/pipelineOrchestrator.ts#L137-L286) confirms the exact formula used by the UI KPI:

```ts
const ran = ledger.filter((l) => !l.sggSkipped);
const sggMs = ran.map((l) => l.sggMs).filter((x) => x > 0).sort((a, b) => a - b);
const typical = sggMs.length ? sggMs[Math.floor(sggMs.length / 2)] : 0; // median of the 7 executed passes
const skipped = ledger.length - ran.length; // 21 - 7 = 14 skipped frames
savedMs = skipped * typical;
```

Thus, **`model time saved` is NOT a fixed benchmark constant** — it is `14 × median(sggMs)` computed dynamically from whichever 7 forward passes ran in *that specific session*:

| Run Environment | Median `sggMs` across 7 Real Passes | `skipped × median` Displayed | Notes |
| :--- | :--- | :--- | :--- |
| **Phase 2 Bare Headless Probes** (`task-12856/12867/12881`) | `~214–229 ms` (warm WebGPU, no capture) | **`3.0 – 3.2 s`** | Bare browser without CursorCam frame-capture load |
| **Phase 3 CursorCam Raw Recording** (`selective_memory_main.mp4`) | `~521 ms` (e.g., F1 `2.1 s`, F4 `667 ms`, F10 `452 ms`, F19 `326 ms`) | **`7.3 s`** | Continuous `2560×1600` CDP capture added GPU contention during inference |
| **Cold Warmup Check Run** (`step-06.jpg`) | `~1.63 s` | **`22.8 s`** | First-boot shader/WebGPU warmup slowed early passes |

### Editorial Decision Taken

1. Because `model time saved` is hardware- and capture-load dependent (varying from `3.0 s` to `7.3 s` to `22.8 s`), **the voiceover omits the `model time saved` figure** rather than citing `7.3 s` or `3.0 s` as a standalone speedup claim.
2. **Model time saved** (an estimate of skipped `sggMs`) and **end-to-end wall-clock difference** (`8.2–8.9 s` vs. `14.0 s` measured in Phase 2 headless probes) are kept strictly distinct and never conflated.

---

## 2. Verification Table of All Numerical & Factual Claims Used

| Claim Used in Narration / On-Screen Card | Status | Source Evidence |
| :--- | :--- | :--- |
| **21 observations = 7 original desk states + simulated recaptures** | **Verified** | [demoSequence.ts](file:///D:/Minor/friend_web_demo/workspace-retrieval-web/src/utils/demoSequence.ts#L9-L77): `buildDemoFiles(2)` generates 7 original `desk_1..7.png` + 2 noisy recaptures ($\pm 3\%$ gain, $\sigma=3$ Gaussian noise) per state. |
| **Frame 1:** Initial `FULL` build, `8` new objects, `20` relations, `56 / 5,112` pairs | **Verified** | Recorded in `selective_memory_main.mp4` (`still-03-step-11.png`). |
| **Frame 2:** `REUSE`, `0.0% changed`, model skipped, `20` relations kept from memory (`MEM`) | **Verified** | Recorded in `selective_memory_main.mp4` (`still-05-step-21.png` + `00:40` still). |
| **Frame 4:** `SELECTIVE`, `10.3% changed`, yellow region overlay, `30 / 5,256` pairs, `14` kept from memory, `2` invalidated | **Verified** | Recorded in `selective_memory_main.mp4` (`still-06-step-26.png`). |
| **Frame 10:** `FULL` rebuild, `86.3% changed` (`> 50%` threshold) | **Verified** | Recorded in `selective_memory_main.mp4` (`still-07-step-32.png`). No claim made about phone or closed laptop detection. |
| **Frame 13:** `SELECTIVE`, `book_001` marked `HELD` (`25%`) | **Verified** | Recorded in `selective_memory_main.mp4` (`01:52` contact sheet / `step-39.jpg`). |
| **Frame 19:** `SELECTIVE`, `book_001` marked `missing`, `book_001 on workspace_surface_001` ended; book remains visually in frame | **Verified** | Recorded in `selective_memory_main.mp4` (`still-10-step-47` / `02:08` still). Narrated explicitly as a detector miss in the changed area, not physical removal. |
| **History Query (`Where was the book last seen?`):** Retrieves `Frame 18` (`33%` confidence) from history | **Verified** | Recorded in `selective_memory_main.mp4` (`still-11-step-52.png` / `still-12-step-57.png`). Qualified explicitly as `33%` confidence from stored observation history. |
| **Selective Summary:** `7/21` model runs per photos, `0.2%` of relation pairs scored, `3` flickers blocked | **Verified (Identical across all runs)** | Identical in both Phase 2 bare probes and Phase 3 `selective_memory_main.mp4` (`still-12-step-57.png`). |
| **Baseline Summary:** `21/21` model runs per photos, `100%` of relation pairs scored, `0` flickers blocked | **Verified (Identical across all runs)** | Identical in both Phase 2 baseline run and Phase 3 `selective_memory_baseline.mp4` (`still-05-step-10.png`). |
