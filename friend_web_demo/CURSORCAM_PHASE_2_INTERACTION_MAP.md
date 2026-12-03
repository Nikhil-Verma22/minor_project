# Phase 2 CursorCam Interaction Map

**Target URL:** `http://localhost:5173`  
**Project Root:** [D:\Minor\friend_web_demo\workspace-retrieval-web](file:///D:/Minor/friend_web_demo/workspace-retrieval-web)  
**Verified Viewport:** `desktop` (`1280×800`) inside CursorCam `v1.2.0` (`Chrome 158.0.8127.38`)

---

## 1. Verified Accessible Selectors & CursorCam Targets

Every target below was verified via `cursorcam inspect`, `cursorcam check`, and live Playwright probes:

### Header & Workspace Controls

| UI Element | Reliable CursorCam Target | Notes |
| :--- | :--- | :--- |
| Domain selector (`Student workspace`) | `role=combobox[name='Workspace']` | Use `"showList": true` if opening options in video |
| Toggle Sequence / Frame / List / Chat | `role=button[name='Toggle Sequence panel']` / `'Toggle Frame viewer'` / `'Toggle Objects and Relations list'` / `'Toggle Chat assistant'` | Header toggle icons |
| Header Upload button | `{"find": "role=button[name='Upload images']", "nth": 0}` | Duplicate `Upload images` exists in empty viewer |

### Sequence Rail (Left Panel)

| UI Element | Reliable CursorCam Target | Notes |
| :--- | :--- | :--- |
| Play 21-frame demo (empty state) | `role=button[name='Play desk demo']` | Triggers `buildDemoFiles(2)` |
| Load single sample photo | `role=button[name='Load sample photo']` | Loads `sample_workspace_1.jpg` |
| Select / check single frame `N` (`1..21`) | `role=button[name='Select frame N']` | e.g. `Select frame 1`, `Select frame 4`, `Select frame 13`, `Select frame 19` |
| Deselect frame `N` | `role=button[name='Deselect frame N']` | Button label flips once selected |
| Select all frames | `role=button[name='Use all frames']` | **Ambiguous when empty** (`Comparing 0` vs viewer); unique once 1 frame is selected |
| Clear selected frames | `{"find": "role=button[name='Clear']", "nth": 0}` | Use `nth: 0` because `Ask` panel also renders a `Clear` button once chat has messages |
| Delete frame `N` | `role=button[name='Delete frame N']` | Opens confirmation modal (`Delete Frame N?`) |
| Confirm delete inside modal | `role=button[name='Delete frame']` | Cancels via `role=button[name='Cancel']` |
| Sequence `...` overflow menu | `role=button[name='More actions']` or `.rail-actions button >> nth=-1` | Contains **Export history (JSON)** and **Clear all** |

### Center Viewer (`Workspace viewer`)

| UI Element | Reliable CursorCam Target | Notes |
| :--- | :--- | :--- |
| Single-frame heading | `role=heading[name='Frame N']` | Unique once 1 frame is active |
| 21-frame loaded heading | `role=heading[name='Comparing 21 frames']` | **Use this instead of `text=21 frames`** (which matches 4 elements) |
| Overlay modes | `{"find": "role=button[name='Focus']", "exact": true}`, `'Objects'`, `'Relations'`, `'Photo only'` | Exact match avoids matching tab `Objects N` / `Relations N` |
| Clear focused object | `text=Clear focusEsc` | Or press `Escape` |

### Right Top Inspector (`Objects`, `Relations`, `Memory`)

| UI Element | Reliable CursorCam Target | Notes |
| :--- | :--- | :--- |
| Inspector tabs | `role=tab[name^='Objects']` / `role=tab[name^='Relations']` / `role=tab[name^='Memory']` | Tab text appends live counts (e.g. `Memory 14↷`) — use prefix/regex or CSS `#inspector-tab-objects`, `#inspector-tab-relations`, `#inspector-tab-memory`! |
| Memory mode toggle | `role=button[name='Selective memory']`, `role=button[name='Baseline']` | Inside `role=group[name='Memory mode']` |
| Replay demo (once frames exist) | `role=button[name='Replay demo']` | Triggers `window.confirm(...)`; pass `"dialog": "accept"` on this step! |
| Show changed areas toggle | `label=Show changed areas` (or `.mem-overlay-toggle input`) | Toggles `32×24` yellow heatmap over photo |
| Memory Decision Strip cell `F1..F21` | `{"find": ".mem-strip-cell", "nth": 0}` .. `{"find": ".mem-strip-cell", "nth": 20}` | Do **not** use `role=listitem[name='F1']` (accessible name includes `F1 Full` / `F4 Selective`). `nth` is `frameIndex - 1`. |
| Collapse / restore Ask panel | `role=button[name='Hide Chat panel']` / `role=button[name='Toggle Chat assistant']` | Collapsing Chat expands Inspector to 100% height so Decision Card + Validity Timeline fit cleanly without scrolling |

### Right Bottom Workspace Assistant (`Ask`)

| UI Element | Reliable CursorCam Target | Notes |
| :--- | :--- | :--- |
| Query scope buttons | `role=button[name='Selected']`, `'History'`, `'All'`, `'Graph'`, `'Visual'` | Avoid `Visual` (triggers 496 MB SmolVLM download) |
| Suggestion chips | `role=button[name='Where is the laptop?']`, `'What changed between frames?'`, `'Which objects are on the workspace surface?'` | Avoid `Where was my phone last seen?` without `Graph` (`/sgg`), as phone is undetected in desk frames |
| Query input | `role=textbox[name='Ask a question about the workspace']` | Note: placeholder reads `"Where did I leave my headphones?"`, accessible name is `"Ask a question about the workspace"` |
| Submit button | `role=button[name='Ask']` | Enabled once textbox is non-empty |
| Provenance jump button | `role=button[name='Show in Frame 9']`, `role=button[name='Show in Frame 18']`, `role=button[name='Show in Frame 1']` | Click jumps directly to that frame and focuses the target bbox |
| Telemetry drawer | `role=button[name='Diagnostics']` / `role=button[name='Close diagnostics']` | Tabs: `#diag-tab-telemetry`, `#diag-tab-logs` |

---

## 2. Required Waits & Critical State Transitions

1. **Initial Model Readiness (Mandatory First Wait):**
   - Always start steps after initial `{ "pause": 600 }` with:
     `{ "waitFor": "text=Detector ready" }` (`timeout: 30000` in top-level steps config).
   - Confirms WebGPU worker initialization (`REACT++ on WebGPU`) before any click.
2. **Waiting for 21-Frame Desk Sequence Completion:**
   - Triggered by `Play desk demo` or `Replay demo` (`"dialog": "accept"`).
   - Wait on **`{ "waitFor": "role=heading[name='Comparing 21 frames']" }`** (completes in ~`8–9 s` under Selective Memory and ~`14 s` under Baseline). Follow with `{ "waitFor": "role=button[name='Replay demo']" }` if you need to guarantee `demoRunning === false` before clicking toggles.
3. **Switching From `Comparing 21 frames` to a Crisp Single Frame:**
   - Clicking `F4` in `.mem-strip-cell` updates the **Memory Decision Card**, **NOT** the center `Workspace viewer` selection when 21 frames are checked.
   - Reliable 2-click sequence to inspect Frame $N$ cleanly:
     1. `{ "click": { "find": "role=button[name='Clear']", "nth": 0 } }`
     2. `{ "click": "role=button[name='Select frame N']" }`
     3. *(Optional)* `{ "click": { "find": ".mem-strip-cell", "nth": N - 1 } }` (only needed when viewing `Memory` tab).
4. **Preparing for Historical / Change NLQ Queries (`History` / `All`):**
   - Because `QueryExecutor` filters `obsHistory` to checked `Use for answers` frames (`queryExecutor.ts:668`), always click **`role=button[name='Use all frames']`** before submitting `"Where was the laptop last seen?"` or `"What changed between frames?"`.
   - Wait for the provenance link button (`{ "waitFor": "role=button[name='Show in Frame 9']" }`) before clicking it.

---

## 3. Dataset, Model Files & Upload Dependencies

All assets are self-contained inside [workspace-retrieval-web/public](file:///D:/Minor/friend_web_demo/workspace-retrieval-web/public) and served by Vite on `http://localhost:5173`:

- **ONNX Models (`public/models/`):**
  - `react_pp_yolo12n_det.onnx` + `react_pp_yolo12n_rel.onnx` (split REACT++ detector + relation head used by the app)
  - `react_pp_yolo12n.onnx` (monolithic baseline/fallback export)
- **21-Frame Desk Sequence (`public/samples/desk/`):**
  - `desk_1.png` through `desk_7.png` (generated into 21 observations in-browser by [demoSequence.ts](file:///D:/Minor/friend_web_demo/workspace-retrieval-web/src/utils/demoSequence.ts))
- **Single-Image Upload Fixture (`public/samples/`):**
  - `D:\Minor\friend_web_demo\workspace-retrieval-web\public\samples\sample_workspace_1.jpg` (compatible with CursorCam `{ "upload": "...", "into": "input[type='file']" }` if demonstrating manual upload).
- **Avoid Remote Model Downloads:** Keep `SmolVLM-500M` (`496.1 MB` HuggingFace WebGPU weights) on standby by never sending `Visual` queries or unmatched entities without `Graph` (`/sgg`).

---

## 4. Safe State Persistence & Reset Procedure

- **Between CursorCam Runs:** CursorCam launches Chrome with an isolated temporary user-data directory on every `check` / `record` / `run` call (unless `--profile` is specified), so IndexedDB (`workspace_retrieval_db`) and `localStorage` (`selective_memory_enabled`) automatically start completely clean on every recording!
- **In-App Reset During a Single Recording:**
  1. Clicking **`Replay demo`** (`"dialog": "accept"`) atomically calls `handleClearMemory()` (clearing `workspace_retrieval_db` for `ws_default`), preserving the active `Selective memory` / `Baseline` policy, and immediately streams all 21 desk frames from scratch.
  2. Manual full reset: Click **`...`** overflow menu in `Sequence` → click **`Clear all`** (or delete individual frames with `Delete frame N` → `Delete frame`).
- **Dev Server Check Before Recording:** Confirm `http://localhost:5173` responds `200` (Vite server currently running in `D:\Minor\friend_web_demo\workspace-retrieval-web` via `npm run dev -- --port 5173 --host localhost`).
