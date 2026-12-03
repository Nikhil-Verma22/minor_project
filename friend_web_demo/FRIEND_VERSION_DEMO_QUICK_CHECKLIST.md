# One-Page Demo Recording Checklist (`friend_web_demo`)

Keep this alongside OBS while recording at **1920 × 1080** (100% zoom, clean Chrome profile or Incognito).

## Pre-Flight (30 sec before hitting Record)
- [ ] Server running: `cd D:\Minor\friend_web_demo\workspace-retrieval-web && npm run dev` (`http://localhost:5173`)
- [ ] Bottom bar shows green **`Detector ready` `REACT++ on WebGPU`** and **`Memory 0 objects across 0 frames`**
- [ ] **`Selective memory`** selected (not `Baseline`) and **`Show changed areas`** checked
- [ ] `Ask` thread empty; `Sequence` empty (clean IndexedDB)

## Shot Sequence (~6 min 30 s)
1. **Intro & Empty Workbench (0:00–0:40)**
   - Hover status bar (`REACT++ on WebGPU`), `Play desk demo`, `Objects 0 / Relations 0 / Memory 0↷`.
2. **Run 21-Photo Desk Demo (0:40–1:15)**
   - Click **`Play desk demo`** -> wait ~18 s for `F1..F21` -> highlight **`7/21` runs**, **`0.2%` pairs (`174 / 111,966`)**, **`3` flickers blocked**, **`Memory 14↷`**.
3. **`F1` FULL → `F2` REUSE (1:45–2:25)**
   - Click **`F1`** (`Full rebuild`, `56 / 5,112 pairs`).
   - Click **`F2`** (`Reused from memory · 0.0% changed`, `model skipped`, `0 / 42 pairs`).
4. **`F4` SELECTIVE → `F10` FULL Fallback (2:25–3:05)**
   - Click **`F4`** (`10.3% changed`, mug heatmap, `30 / 5,256 pairs`, `2 invalidated`).
   - Click **`F10`** (`86.3% changed > 50%`, `42 / 6,480 pairs`, automatic full rebuild).
5. **Hero Frame `F13` Deep-Dive (3:05–4:10)**
   - Click **`F13`** (`10.0% changed`, **`10 / 4,556 pairs`**, `1 held`).
   - Open **`Objects 6`**: hover **`book_001 HELD`** (`book, seen in Frame 4–18`).
   - Open **`Relations 12`**: hover **`MEM`** and **`NEW`** tags -> flash **`Graph`** -> back to **`List`**.
   - Click **`cup_001`** (`Focus` mode: 4 relation vectors + Focus strip) -> **`Esc`** / **`Clear focus`**.
6. **`F19` `MISSING` + Validity Timeline (4:10–4:50)**
   - Switch to **`Memory`** tab -> click **`F19`** (`5.5% changed`, `1 missing`, `book_001` ended).
   - Click header **`Toggle Chat assistant`** icon to expand `Memory` -> show **`Relationship validity timeline`** (`book_001`: `F4–F6`, `F10–F18` vs `cup_001`: `F1–now`) -> restore `Ask`.
7. **Multi-Frame Diff & Assistant Retrieval (4:50–5:50)**
   - `Sequence`: **`Clear`** -> tick **`Frame 10`** & **`Frame 13`** (`Comparing 2 frames`) -> ask **`What changed between frames?`** (`cup_001 shifted ~247px`).
   - `Sequence`: **`Clear`** -> tick **`Frame 21`** -> ask **`Where is the cup?`** (disambiguation) -> ask **`Where is the laptop?`** (`From memory, last seen in Frame 9`) -> click **`Show in Frame 9`** (`laptop_001` highlighted at `95%`).
   - *(Optional boundary check)*: **`What is inside the closed drawer?`** (occluded refusal) or **`Graph`** + **`Where is the phone?`**.
8. **Baseline Comparison & Diagnostics (5:50–6:30)**
   - **`Memory`** tab -> click **`Baseline`** -> click **`Replay demo`** -> confirm.
   - Show **`21/21` runs**, **`100%` (`112,294` pairs)**, `~8.4 s` model time.
   - Click **`F13`** (`4,556 / 4,556 pairs`, `497 ms`, `book_001` ended) and **`F14`** (`6` flicker edits on noisy unchanged frame) + fragmented Baseline timeline.
   - Open **`Diagnostics`** -> flash **`Telemetry`** & **`Session logs`** -> close.

## Never Trigger Live While Recording
- **Avoid** single-frame queries on `Selected` about absent objects without `/sgg` (e.g., `"What is beside the laptop?"` with only 1 frame ticked, or `"What color is cup_001?"`) — they launch the ~518 MB `SmolVLM` Hugging Face download (`Loading the visual model...`).
- **Distinguish clearly in narration:** Desk demo = 7 states + 14 simulated noisy re-captures; offline CPU video numbers (`96% / 76%` overhead clip, `62% / 34%` coffee clip) & STTran (`coffee`/`phone` clips) are pre-computed benchmark artifacts.
