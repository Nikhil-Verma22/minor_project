# Phase 2 Application Audit — Selective Scene-Graph Memory Web Demo

**Audited Application:** [D:\Minor\friend_web_demo\workspace-retrieval-web](file:///D:/Minor/friend_web_demo/workspace-retrieval-web) (`http://localhost:5173`)  
**Browser Audited In:** CursorCam hidden Google Chrome `158.0.8127.38` (`1280×800` desktop viewport)  
**Audit Date:** 2026-12-02  
**Status:** Verified end-to-end (Selective Memory, Split REACT++ WebGPU, Identity Association, NLQ Retrieval, Baseline Comparison, Upload/Delete, Reload Persistence)

---

## 1. Actual Application Structure & Functionality

A 100% client-side **React 19 + TypeScript + Vite** 3-column workbench built around persistent **IndexedDB** (`workspace_retrieval_db`) and **Web Worker** ONNX inference:

1. **Header (`52px`):** App title (`Object Retrieval`), `Workspace` domain selector (`Student workspace`, `Home office`, `Art and craft`, `Electronics maker`, `Repair and maintenance`), 4 pane visibility toggles (`Toggle Sequence panel`, `Toggle Frame viewer`, `Toggle Objects and Relations list`, `Toggle Chat assistant`), and `Upload images`.
2. **Left Rail — `Sequence` (`256px`):** Chronological frame list with thumbnails, elapsed time gaps (`3 s later`), `Use for answers` checkboxes, `Use all frames`, `Clear`, `...` More menu (Export JSON / Clear all), per-frame `Delete frame N` modal dialog, and bottom `Add frames` dropzone.
3. **Center Pane — `Workspace viewer`:**
   - Single-frame view (`Frame N`, native dimensions, object/relation count), 2-column side-by-side comparison (`Comparing 2 frames`), or multi-column grid (`Comparing 21 frames`).
   - Overlay mode switcher (`Focus`, `Objects`, `Relations`, `Photo only`) + `Overlay` opacity slider (`0–100%`) + bottom `Focused object` detail bar (`Class`, `Confidence`, `Box`, `Relations`, `Clear focus Esc`).
   - **Selective Memory Overlays (`ChangeOverlay`):** Mode pill (`Full rebuild · first photo`, `Full rebuild · X% changed`, `Selective update · X% changed`, `Reused from memory · 0.0% changed`) and an optional `32×24` yellow changed-cell grid when `Show changed areas` is enabled.
4. **Right Column (`400px` split `36%` top / `64%` bottom):**
   - **Top Inspector Tabs (`Objects`, `Relations`, `Memory`):**
     - `Objects`: Persistent instances with `held`, `updated`, or `new` memory tags, `seen in Frame X–Y` notes, unmapped label indicator, and confidence bar.
     - `Relations`: Directed `<subject, predicate, object>` triplets with `MEM` (`preserved`) and `NEW` (`added`) tags, or interactive SVG `Graph` view.
     - `Memory`: `Replay demo` button, **`Selective memory` / `Baseline`** toggle, `Show changed areas` checkbox, 4 KPI cards (`model runs per photos`, `model time saved`, `% of relation pairs scored`, `flickers blocked`), `Update decision per photo` strip (`F1..F21`), `Frame Decision Card` (per-frame Objects, Relations, Detector/Relation-head timings, and `ENDED THIS FRAME`), and `Relationship validity timeline` (`EdgeTrack` interval bars).
   - **Bottom Workspace Assistant (`Ask`):** Deterministic NLQ parser + `Fuse.js` entity resolver across `Selected`, `History`, `All`, `Graph` (`/sgg`), and `Visual` (`/visual`) scopes, returning structured answers, supporting triplets, clickable `Show in Frame N` provenance buttons, `How did I answer?` traces, and disambiguation buttons when multiple instances match (e.g. `cup_001`, `cup_002`, `cup_003`).
5. **Footer Status Bar (`30px`):** Live status badges (`Detector ready REACT++ on WebGPU`, `Memory N objects across M frames`, `Visual model SmolVLM on standby`) and `Diagnostics` popover (`Telemetry` + buffered `Session logs` with JSON/CSV export).

### Model Architecture & Selective Policy Verified in Code + Runtime

- **Split REACT++ Engine:** Uses `react_pp_yolo12n_det.onnx` + `react_pp_yolo12n_rel.onnx` (`ReactPlusPlusOnnxWebEngine`) so `DETECT` runs first, the app filters proposal pairs (`5,112`–`6,480` all pairs down to `0`–`56` relevant pairs), and `RELATE` evaluates only pairs touching changed/new objects on selective updates (or `'all'` pairs in Baseline mode).
- **Change Detector (`src/memory/changeDetector.ts`):** Builds `160 px`-wide area-averaged RGB signatures, compensates per-channel exposure drift, evaluates a `32×24` cell grid (`pixelThreshold: 28`, `cellFraction: 0.2`, `dilate: 1`), returning `rawChangedRatio` ($\rho$) in `< 5 ms`.
- **Update Policy (`src/memory/selectiveMemory.ts`):**
  - $\rho < 1\%$ → **Reuse** (skip REACT++, carry graph forward).
  - $1\% \le \rho \le 50\%$ → **Selective** (run REACT++, commit edits only for dirty objects covering $\ge 25\%$ changed cells; keep unchanged-object edges to suppress flicker; mark undetected objects in unchanged cells **`held`** with `0.85` decay and `< 0.15` expiry).
  - $\rho > 50\%$ or first frame → **Full** rebuild.

---

## 2. Verified Demonstration Scenarios (21-Frame Desk Sequence)

The 21-frame demo (`buildDemoFiles(2)`) interleaves 7 fixed-camera desk photos (`desk_1.png`–`desk_7.png`, frames `1, 4, 7, 10, 13, 16, 19`) with 2 simulated re-captures per state ($\pm 3\%$ exposure drift + Gaussian sensor noise $\sigma = 3$, frames `2–3, 5–6, 8–9, 11–12, 14–15, 17–18, 20–21`). Measured live in CursorCam's hidden Chrome browser (`WebGPU` active):

| Frame(s) | Underlying Scene Change | Verified Mode & $\rho$ | Verified Behavior & UI Evidence |
| :--- | :--- | :--- | :--- |
| **F1** (`desk_1.png`) | Initial desk: mug on book, open laptop | **Full** (`first photo`) | Model `681 ms` (`363 ms` det + `300 ms` rel), **`56 / 5,112`** pairs; **`8` new objects** (`laptop_001` 94%, `cup_001` 84%, `vase_001` 46%, `wall_001`, `cup_002`, `wall_002`, `cup_003`, `workspace_surface_001`), **`20` new relations**. |
| **F2–F3** (`desk_1` recaptures) | Unchanged scene + noise/exposure drift | **Reused** (`0.0% changed`) | Detector `2.3 ms`, **model skipped** (`0 / 42` pairs); **`8` unchanged**, **`20` relations kept (`MEM`)**, `0` churn. |
| **F4** (`desk_2.png`) | Mug moved right of laptop (+ book visible) | **Selective** (`10.3% changed`, 2 regions) | Detector `4.6 ms`, model `240 ms` (`188 ms` det + `33 ms` rel on **`30 / 5,256`** pairs); yellow heatmap highlights moved mug & book regions; `7` unchanged, `1` updated, `1` new (`book_001` 38%), `14` `MEM`, `4` re-confirmed, `2` added, `2` invalidated (`ENDED THIS FRAME`). |
| **F7** (`desk_3.png`) | Book replaced by open planner | **Selective** (`12.4% changed`, 2 regions) | Model `197 ms`, **`24 / 5,112`** pairs; **`vase_001` marked `HELD`** (`1` object held in unchanged region), `2` missing, `5` `MEM`, `6` invalidated. |
| **F10** (`desk_4.png`) | Laptop closed, phone placed on it | **Full** (`86.3% changed`) | Global pixel change $> 50\%$ triggers **Full rebuild fallback** (`223 ms`, `42 / 6,480` pairs); `laptop_001` disappears from detections (`seen in Frame 1–9`) and **`ENDED THIS FRAME`** closes `laptop_001 on workspace_surface_001` etc. *(Note: REACT++ does **not** detect the closed laptop or the phone here.)* |
| **F13** (`desk_5.png`) | Phone removed, mug moved onto laptop | **Selective** (`10.0% changed`, 1 region) | Model `158 ms`, **`10 / 4,556`** pairs (`22 ms` rel); **`book_001` marked `HELD`** (`25%`, `seen in Frame 4–18`), **`8` relations `MEM`**, `2` added (`cup_001 in front of wall_001`, `cup_001 next to cup_002`). |
| **F16** (`desk_6.png`) | Planner closed back into book | **Selective** (`8.7% changed`, 1 region) | Model `237 ms`, **`12 / 5,256`** pairs; **`cup_002` marked `HELD`**, `11` relations `MEM`. |
| **F19** (`desk_7.png`) | Book swapped for thin notebook | **Selective** (`5.5% changed`, 1 region) | **`book_001` marked `missing`** (`0` held, `1` missing), **`ENDED THIS FRAME: book_001 on workspace_surface_001`**, **`0 / 5,550`** relation pairs needed (`0 ms` rel head), `11` relations `MEM`. |
| **F20–F21** (`desk_7` recaptures) | Unchanged final state | **Reused** (`0.0% changed`) | Detector `0.3 ms`, **model skipped**; `6` unchanged objects, `11` relations `MEM`. |

### Historical Retrieval (`Ask` Assistant) Verified Results

| Query & Scope | Required Precondition | Actual Verified Response |
| :--- | :--- | :--- |
| **`Where is the cup?`** (`Selected`, Frame 21) | Frame 21 selected | **Interactive Disambiguation:** Identifies `cup_001`, `cup_003`, `cup_002` with exact bboxes, clickable `cup_001 Frame 21` pills, and `Show in Frame 21`. |
| **`Which objects are on the workspace surface?`** (`Selected`, Frame 21) | Frame 21 selected | Lists `cup (cup_001), vase (vase_001), cup (cup_002), cup (cup_003)` with triplet confidences and `Show in Frame 21`. |
| **`Where was the laptop last seen?`** (`History`) | **All frames checked** (`Use all frames`) | **`From memory, last seen in Frame 9`** — `laptop_001` last observed in `seq_001_frame_009` at `[522, 16, 1256, 524]` with clickable **`Show in Frame 9`** (jumps viewer to Frame 9 and highlights `laptop_001`). |
| **`Where was the book last seen?`** (`History`) | **All frames checked** (`Use all frames`) | **`From memory, last seen in Frame 18`** — `book_001` last observed in `seq_001_frame_018` at `[333, 413, 751, 635]` with **`Show in Frame 18`**. |
| **`What changed between frames?`** (`All`) | **2+ frames checked** (`Use all frames`) | **`From memory, last seen in Frame 1`** — Full diff between Frame 1 and Frame 21 (`Formed`, `Discontinued`, `Disappeared: wall_002, laptop_001`, `Moved: cup_001 ~308px`, `Stable` objects) + **`Show in Frame 1`**. |

### Selective Memory vs. Baseline Comparison (Measured Live on All 21 Frames)

| Metric (Same 21 Desk Frames, Hidden Chrome WebGPU) | Selective Memory (Default) | Baseline (`Baseline` Toggle) |
| :--- | :--- | :--- |
| **End-to-End 21-Frame Wall Time** | **`8.2 – 8.9 s`** (`8166–8946 ms`) | **`14.0 s`** (`14045 ms`) |
| **Model Runs / Photos** | **`7 / 21`** (`14` skipped) | **`21 / 21`** (`0` skipped) |
| **Model Time Saved (UI KPI)** | **`3.0 – 3.2 s`** *(up to `22.8 s` on cold warmup)* | **`0 ms`** |
| **Relation Pairs Scored** | **`0.2%`** (e.g. `56/5,112`, `30/5,256`, `0/5,550`) | **`100%`** (e.g. F2: `4,692/4,692`, F4: `5,256/5,256`) |
| **Flickers Blocked (UI KPI)** | **`3`** | **`0`** |
| **Frame 2 (`0.0%` pixel change) Behavior** | `REUSE` — model skipped, `0` relation churn | `FULL` (`286 ms`) — `1` false new + `1` missing object, `6` relations churned (`2` added, `4` invalidated) |

---

## 3. Browser Compatibility Findings (CursorCam Hidden Chrome)

- **WebGPU Acceleration:** `navigator.gpu` + adapter work natively in CursorCam's hidden Chrome `158.0.8127.38`. Status bar confirms **`Detector ready REACT++ on WebGPU`**.
- **Inference & Downloads:** All ONNX models (`react_pp_yolo12n_det.onnx`, `react_pp_yolo12n_rel.onnx`, `react_pp_yolo12n.onnx`) and desk sample PNGs (`desk_1..7.png`) are served locally from `public/`. Zero network dependency unless SmolVLM is triggered.
- **Upload, Delete & Persistence:**
  - Single-frame delete opens an accessible confirmation dialog (`Delete Frame 21?` → `Delete frame`) and updates IndexedDB cleanly.
  - File uploads via `<input type="file">` (checked with `public/samples/sample_workspace_1.jpg`) append cleanly to the sequence.
  - Page reload restores all frames, instances, ledger records, and edge tracks from IndexedDB (`21 frames, 1 used for answers`).
- **Console / Page Errors:** `pageErrors: []` (zero uncaught JS exceptions). Only benign ORT C++ warnings appear in console (`VerifyEachNodeIsAssignedToAnEp` assigning shape ops to CPU).

---

## 4. Known Limitations, Quirks & Blockers for Demo Planning

1. **CRITICAL — Avoid Unintended SmolVLM-500M Download:**
   - The underlying OpenPSG checkpoint labels the mug as **`cup`** (`cup_001`), NOT `mug`, and does **not** detect the `phone` in `desk_4.png` or closed laptop in `desk_4–7.png`.
   - Asking `"Where is the mug?"` or `"Where was my phone last seen?"` in default `Selected` mode (without `/sgg` or `Graph`) misses structured SGG entities and triggers a **`496.1 MB` SmolVLM download** (`smolvlm.worker.ts`), disabling the `Ask` input!
   - **Rule for Demo:** Query actual detected classes (**`cup`**, **`laptop`**, **`book`**, **`vase`**, **`workspace surface`**) OR use **`Graph` (`/sgg`)** when showing negative/missing lookup safety.
2. **CRITICAL — `History`/`All` NLQ Still Filters to Checked Frames:**
   - `QueryExecutor` filters `obsHistory` by `selectedFrameIds` (`Use for answers` checkboxes) even when the `History` or `All` tab is active (`queryExecutor.ts:668`). If only Frame 21 is checked, `"Where was the laptop last seen?"` falsely reports not observed! Always click **`Use all frames`** before running historical/cross-frame NLQ queries.
3. **CRITICAL — 21-Frame Grid vs. Single-Frame Viewer:**
   - After `Play desk demo` finishes, all 21 frames have `Use for answers` checked, putting the center pane into `Comparing 21 frames` (tiny list rows rather than large photo + change heatmap). Clicking **`Clear`** then **`Select frame N`** switches to the crisp single-frame view; clicking two frames shows side-by-side comparison.
4. **Right Column Height at `1280×800`:**
   - Because `Inspector` occupies `36%` of the right column height, the Memory KPI strip, `Frame Decision Card`, and `Relationship validity timeline` require scrolling unless **`Hide Chat panel`** is clicked temporarily during the Memory/Timeline review.
5. **Minor UI Telemetry String Quirk:**
   - `Diagnostics -> Telemetry` renders `Execution provider: WASM SIMD` when inspecting a `REUSE`-skipped frame (like Frame 21, `0 ms`), and lists `react_pp_yolo12n.onnx` even though the split `_det`/`_rel` models executed. Stick to the bottom status bar (`REACT++ on WebGPU`) and Memory KPIs in the demo.
