# Phase 2 Demo Storyboard — Selective Scene-Graph Memory

**Target Runtime:** ~70–80 seconds (concise research-project demonstration at `1080p @ 60 fps`)  
**Capture Framing Note:** Full-bleed (`"background": "none"`) ready for Lemo-Opuscar post-production; desktop viewport `1280×800`.  
**Strict Rule:** Zero SmolVLM triggers — all queries target verified SGG/Memory labels (`cup`, `laptop`, `book`, `workspace surface`) or `Graph` (`/sgg`).

---

## Chapter Overview

| # | Chapter | Approx. Duration | Core Visual Proof |
| :--- | :--- | :--- | :--- |
| **1** | Workspace Injection | `8 s` | Cold-start `REACT++ on WebGPU` readiness → launching the 21-frame desk observation stream |
| **2** | Initial Scene Understanding | `10 s` | Frame 1 **`Full rebuild`** (`681 ms`, `56 / 5,112` pairs, `8` objects, `20` directed relations) |
| **3** | Temporal Memory Reuse | `8 s` | Frame 2 (`0.0% changed`, model skipped, `2.3 ms` detector) + `MEM`-tagged relations |
| **4** | Selective Scene Update | `13 s` | Frame 4 (`10.3% changed` yellow heatmap on moved mug & book, `30 / 5,256` pairs) + Frame 10 `Full` fallback (`86.3% changed`) |
| **5** | Memory Persistence & Timeline | `12 s` | Frame 13 **`HELD`** (`book_001`) + Frame 19 **`missing`** (`book_001`, `0 / 5,550` pairs) + full `EdgeTrack` Validity Timeline |
| **6** | Historical Retrieval | `13 s` | Natural-language queries (`Where was the laptop last seen?` → **`Frame 9`** jump + `What changed between frames?` diff) |
| **7** | Efficiency Comparison | `10 s` | Live **`Baseline`** toggle vs. **`Selective memory`** (`7/21` vs. `21/21` runs, `0.2%` vs. `100%` pairs, `3` flickers blocked vs. Frame 2 churn) |

---

## Chapter 1 — Workspace Injection (~8 s)

- **Starting State:** Clean app load at `http://localhost:5173` (`0 frames`, `Detector ready REACT++ on WebGPU`).
- **Exact Interactions:**
  1. Brief hold on empty workbench (`pause: 600`) showing `REACT++ on WebGPU` readiness.
  2. Smooth cursor move + click **`Play desk demo`** (`zoom: 1.35`).
  3. Wait for `Comparing 21 frames` (CursorCam's `trimIdle: true` compresses the ~8.5 s ingestion cleanly into ~3 s of brisk progress while the Sequence rail & Memory KPIs count up to `21 frames` and `7/21 model runs`).
- **Expected Visible Result:** All 21 observations appear in `Sequence`; Memory tab opens showing `7/21 model runs per photos`, `0.2% of relation pairs scored`, `3 flickers blocked`.
- **Camera / Zoom:** Start wide; subtle zoom (`1.35×`) on `Play desk demo`, then full view as the 21-frame sequence completes.
- **Narration Idea:** *"In a fixed-camera workspace, incoming observations rarely change the entire room. Here we stream 21 desk photos through our in-browser REACT++ WebGPU pipeline."*
- **Technical Caveat:** Re-captures (`2–3`, `5–6`, etc.) apply simulated $\pm 3\%$ exposure drift + $\sigma = 3$ sensor noise matching `benchmark_memory.ts`.

---

## Chapter 2 — Initial Scene Understanding (~10 s)

- **Starting State:** `Comparing 21 frames` overview with `Memory` tab active.
- **Exact Interactions:**
  1. Click **`Hide Chat panel`** (`zoom: false`) so the Inspector expands to the full right column (`100%` height) — revealing the complete Decision Card & Validity Timeline without clipping.
  2. Click **`Clear`** in the Sequence header (`zoom: false`), then click **`Select frame 1`** (switches center viewer from tiny 21-grid to crisp single-frame view of **Frame 1**).
  3. Click **`F1 Full`** in the Memory strip (`zoom: 1.35`), then hover/click `Objects` or `Relations` tab briefly (or show Focus overlay on Frame 1).
- **Expected Visible Result:** Center viewer shows Frame 1 (`Full rebuild · first photo`, `laptop_001` 94%, `cup_001` 84%, `vase_001` 46% + directed relation arcs). Memory card displays `FULL | Frame 1 | first photo · model 681 ms | new: 8 objects | added: 20 relations | 56 / 5,112 pairs`.
- **Camera / Zoom:** Wide to show Frame 1 image + Decision Card together, then `1.45×` close-up on the `F1 Full` Decision Card (`56 / 5,112 pairs`).
- **Narration Idea:** *"Frame 1 performs a full scene-graph build—detecting eight workspace objects and scoring fifty-six confident proposal pairs to establish twenty initial spatial relations."*
- **Technical Caveat:** Use `Clear` + `Select frame 1` rather than clicking `F1` alone, because `Comparing 21 frames` otherwise stays active in the center canvas.

---

## Chapter 3 — Temporal Memory Reuse (~8 s)

- **Starting State:** Frame 1 selected (`Full rebuild`), Chat hidden (`Memory` panel expanded).
- **Exact Interactions:**
  1. Uncheck Frame 1 (`Select frame 1` / `Clear`) and click **`Select frame 2`** (full-size Frame 2 viewer).
  2. Click **`F2 Reuse`** in the Memory decision strip (`zoom: 1.4`).
  3. Briefly click **`Relations`** tab to highlight **`MEM`** tags on preserved triplets, then back to **`Memory`**.
- **Expected Visible Result:** Green **`Reused from memory · 0.0% changed`** badge on Frame 2; Memory card reads **`REUSE | Frame 2 | 0.0% changed · detector 2.3 ms · model skipped | Object pairs: 0 / 42 | kept from memory: 20`**. `Relations` tab shows green `MEM` badges.
- **Camera / Zoom:** `1.45×` close-up on the `Reused from memory` badge + `model skipped` card line, then quick pan/view on `MEM` relation badges.
- **Narration Idea:** *"When a new frame arrives with sensor noise and exposure drift but zero real scene change, our 160-pixel change detector runs in two milliseconds, skips REACT++ completely, and carries all twenty relations forward from memory."*

---

## Chapter 4 — Selective Scene Update & Full Fallback (~13 s)

- **Starting State:** Frame 2 selected, `Memory` tab open.
- **Exact Interactions:**
  1. Click **`Clear`** → **`Select frame 4`** → click **`F4 Selective`** in Memory strip.
  2. Pause `1.5 s` with **`Show changed areas`** checked so the yellow `32×24` changed-cell grid over the moved mug and book is unmistakable (`zoom: false` to keep both photo & Decision Card visible).
  3. *(Optional beat or direct transition)* Click **`Clear`** → **`Select frame 10`** → click **`F10 Full`** in Memory strip (`86.3% changed` full rebuild when laptop closes).
- **Expected Visible Result:**
  - **Frame 4:** Amber **`Selective update · 10.3% changed`** badge + yellow grid strictly around the moved cup and book; Memory card shows **`14 kept from memory`**, **`4 re-confirmed`**, **`2 added`**, **`2 invalidated` (`ENDED THIS FRAME`)**, and **`30 / 5,256 pairs · 33 ms`**.
  - **Frame 10:** Blue **`Full rebuild · 86.3% changed`** badge demonstrating automatic safety fallback when $> 50\%$ of cells change.
- **Camera / Zoom:** Full view (`zoom: false`) during Frame 4 so the viewer sees the yellow changed-cell grid on the desk *simultaneously* with `30 / 5,256 pairs` in the right panel; brief `1.4×` zoom on `F4` metrics.
- **Narration Idea:** *"When the mug shifts in Frame 4, only ten percent of cells trigger updates—the relation head evaluates just thirty pairs touching dirty objects while fourteen unchanged relations stay locked. Yet if the scene changes globally at Frame 10, the policy automatically falls back to a full rebuild."*

---

## Chapter 5 — Memory Persistence & Relationship Validity Timeline (~12 s)

- **Starting State:** Frame 4 or 10 selected, `Memory` tab expanded (`Hide Chat panel` still active).
- **Exact Interactions:**
  1. Click **`Clear`** → **`Select frame 13`** → click **`F13 Selective`** → click **`Objects`** tab briefly (`zoom: 1.4`) to point out **`book_001 HELD`** (`25%`), then return to **`Memory`**.
  2. Click **`Clear`** → **`Select frame 19`** → click **`F19 Selective`** (`5.5% changed`, **`missing: 1`**, **`ENDED THIS FRAME: book_001 on workspace_surface_001`**, **`0 / 5,550 pairs · 0 ms`**).
  3. Hover/scroll slightly to show the bottom **`Relationship validity timeline`** (`EdgeTrack` interval bars across `F1..F21`, showing open vs. closed intervals like `book_001 on workspace_surface_001 valid F4–F6, F10–F18`).
- **Expected Visible Result:** Clear visual distinction between **held** persistence (Frame 13: detector missed unchanged book, memory keeps it) vs. **missing** departure (Frame 19: book swapped in changed area, validity bar closes, last-seen retained).
- **Camera / Zoom:** `1.45×` close-up on `book_001 HELD`, then `1.45×` close-up on `F19` `ENDED THIS FRAME` + the `Relationship validity timeline` bars.
- **Narration Idea:** *"Memory separates detector misses from real departures: at Frame 13 the temporarily missed book is held safely in memory, whereas at Frame 19 swapping it out cleanly closes its validity interval while preserving its full history."*

---

## Chapter 6 — Historical Retrieval (~13 s)

- **Starting State:** Frame 19 selected, `Memory` expanded.
- **Exact Interactions:**
  1. Click **`Toggle Chat assistant`** to reopen the `Ask` panel.
  2. Click **`Use all frames`** in Sequence (`21 used for answers`) — **essential** so `History`/`All` queries search across Frames `1–21`.
  3. Click **`History`**, type `Where was the laptop last seen?` → click **`Ask`** → wait for `Show in Frame 9`.
  4. Click **`Show in Frame 9`** (`zoom: false` or gentle `1.3×` on the center viewer).
  5. *(Optional follow-up)* Click **`Use all frames`** → **`All`** → click suggestion chip **`What changed between frames?`** (wait for diff summary + `Show in Frame 1`).
- **Expected Visible Result:** Assistant answers **`From memory, last seen in Frame 9`** (`seq_001_frame_009`, bbox `[522, 16, 1256, 524]`). Clicking **`Show in Frame 9`** immediately focuses Frame 9 in the center viewer with **`laptop_001` (`95%`)** highlighted and 7 directed relation arcs rendered.
- **Camera / Zoom:** `1.4×` zoom on the `Ask` response and `Show in Frame 9` click, zooming back out (`zoom: false`) as Frame 9 and `laptop_001` highlight in the center canvas.
- **Narration Idea:** *"Because every object and relation edit is timestamped in IndexedDB, querying where the laptop was last seen retrieves its final visible state at Frame 9 and jumps straight to the bounding-box evidence."*
- **Technical Caveat:** Never query `mug` or `phone` without `/sgg`, as neither label exists in the desk detections and would trigger SmolVLM download. Always ensure `Use all frames` is active before `History`/`All`.

---

## Chapter 7 — Efficiency Comparison (~10 s)

- **Starting State:** All 21 frames loaded under `Selective memory` (or start directly on `Memory` tab).
- **Exact Interactions:**
  1. Click **`Memory`** tab (`Hide Chat panel` optional for big comparison, or keep compact). Pause briefly on Selective KPIs (`7/21 runs`, `3.0+ s saved`, `0.2% pairs`, `3 flickers blocked`).
  2. Click **`Baseline`** in the `Memory mode` toggle → click **`Replay demo`** (accept confirm dialog automatically or via `dialog: "accept"` in CursorCam).
  3. Wait for `Comparing 21 frames` (`Baseline` finishes in ~`14 s` real time; `trimIdle` keeps video crisp).
  4. Click **`F2 Full`** in the `Baseline` strip (`zoom: 1.45`) to show Frame 2 (`0.0% changed`) still running **`4,692 / 4,692 pairs`** (`100%`) and causing **`4` invalidated + `2` added** relation churn!
- **Expected Visible Result:** Side-by-side conceptual contrast (all verified numbers): **`21/21`** model runs vs. **`7/21`**, **`100%`** relation pairs scored vs. **`0.2%`**, **`0`** flickers blocked vs. **`3`**, and `0 ms` saved vs. `3.0–3.2 s` saved (~`40%` end-to-end wall speedup `14.0 s` → `8.2–8.9 s`).
- **Camera / Zoom:** `1.45×` close-up on the top `Memory` KPI grid (`21/21`, `0 ms`, `100%`, `0 flickers blocked`) and `F2` baseline churn card (`4,692 / 4,692 pairs`).
- **Narration Idea:** *"Running the baseline forces all twenty-one full passes and scores a hundred percent of proposal pairs—even churning relations on Frame 2 with zero pixel change. Selective Scene-Graph Memory cuts model passes by two-thirds, reduces relation-head pairs to zero-point-two percent, and eliminates noise flicker entirely."*
