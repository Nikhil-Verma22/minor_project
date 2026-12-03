# Recording Execution Notes — Phase 3

**Application:** [workspace-retrieval-web](file:///D:/Minor/friend_web_demo/workspace-retrieval-web) at `http://localhost:5173`  
**Recorder:** CursorCam `v1.2.0` (hidden Google Chrome `158.0.8127.38`, WebGPU active)  
**Date:** 2026-12-02

---

## 1. Recording Environment & Style Configuration

- **Vite Dev Server:** Verified HTTP `200` on `http://localhost:5173` before recording; local ONNX split checkpoints (`react_pp_yolo12n_det.onnx`, `react_pp_yolo12n_rel.onnx`) and desk photos (`public/samples/desk/desk_1..7.png`) served locally.
- **Viewport & Framing:** `desktop` (`1280 × 800`), `"colorScheme": "dark"`.
- **Full-Bleed Style Applied:**
  ```json
  {
    "background": "none",
    "zoom": { "enabled": true, "max": 1.45, "hold": 300 }
  }
  ```
  - Produces full-bleed `1728 × 1080` (`60 fps`) MP4 captures with no backdrop padding, rounded window frame, shadow, or synthetic browser bar, ready for direct Phase 4 compositing in Lemo-Opuscar.
- **Safety Boundaries Respected:**
  - Zero `Visual` / `/visual` queries and zero unmatched object queries (`mug` / `phone`) so SmolVLM-500M (`496.1 MB`) remained `on standby` throughout.
  - Application source code, `package.json`, and stored assets were not modified.

---

## 2. Selector & Hit-Test Refinements Applied During Validation

Running `cursorcam check` and initial recording caught three real browser/hit-test issues that were fixed before the final recordings:

1. **Substring Collisions on `Select frame N`:**
   - Playwright's default `role=button[name='Select frame 1']` matched 11 buttons (`1`, `10..19`) and `Select frame 2` matched `2`, `20`, `21`.
   - **Fix:** Switched every `Select frame N` step to `{ "find": "role=button[name='Select frame N']", "exact": true }`.
2. **SVG Overlay Pointer Interception (`.change-overlay-badge` & `.mem-tag`):**
   - Hovering `.change-overlay-badge` failed hit-testing (`Step 19` in initial `check`) because `BoundingBoxOverlay`'s `<svg><rect>` sits above `.change-overlay-badge` in DOM painting order.
   - Hovering `.mem-tag.mem-c-reuse` inside `#inspector-relations-panel` failed hit-testing (`Step 22` in first `run`) when long predicates (`connected to`) caused `span.rel-entity` (`wall_001`) to overlap the `MEM` badge box.
   - **Fix:** Targeted `role=heading[name='Frame 2']`, `.mem-badge` inside `.mem-card-head`, and `{ "find": ".rel-row", "within": "#inspector-relations-panel", "nth": 0 }`.
3. **Sequential Recording to Prevent WebGPU Contention:**
   - Running two CursorCam Chrome instances concurrently degraded WebGPU throughput (~`4.5 s`/frame on Baseline, timing out at `90 s` on Frame 20).
   - **Fix:** Increased Baseline step timeout to `120000 ms` (`120 s`) and ran `selective_memory_main.json` and `selective_memory_baseline.json` strictly one after the other.

---

## 3. Reproducible Commands

```powershell
# 1. Validate dry-run
npx cursorcam check D:\Minor\friend_web_demo\video_production\selective_memory_main.json --out D:\Minor\friend_web_demo\video_production\runs
npx cursorcam check D:\Minor\friend_web_demo\video_production\selective_memory_baseline.json --out D:\Minor\friend_web_demo\video_production\runs

# 2. Record & render sequentially in full bleed (run one at a time)
npx cursorcam run D:\Minor\friend_web_demo\video_production\selective_memory_main.json --out D:\Minor\friend_web_demo\video_production\runs --style '{"background":"none","zoom":{"enabled":true,"max":1.45,"hold":300}}'
npx cursorcam run D:\Minor\friend_web_demo\video_production\selective_memory_baseline.json --out D:\Minor\friend_web_demo\video_production\runs --style '{"background":"none","zoom":{"enabled":true,"max":1.45,"hold":300}}'
```
