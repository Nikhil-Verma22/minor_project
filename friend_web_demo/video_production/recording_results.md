# Phase 3 Recording Results & Visual Review

**Deliverable Directory:** [D:\Minor\friend_web_demo\video_production](file:///D:/Minor/friend_web_demo/video_production)  
**Date:** 2026-12-02  
**Inference Provider Verified:** `REACT++ on WebGPU` (SmolVLM remained `on standby`)

---

## 1. Produced Artifacts Summary

| Artifact | Path | Verified Specs / Result |
| :--- | :--- | :--- |
| Main scenario JSON | [selective_memory_main.json](file:///D:/Minor/friend_web_demo/video_production/selective_memory_main.json) | `57 / 57` steps passed (`exitCode: 0`, `warnings: []`) |
| Baseline scenario JSON | [selective_memory_baseline.json](file:///D:/Minor/friend_web_demo/video_production/selective_memory_baseline.json) | `16 / 16` steps passed (`exitCode: 0`, `warnings: []`) |
| Main raw MP4 (full bleed) | [selective_memory_main.mp4](file:///D:/Minor/friend_web_demo/video_production/raw/selective_memory_main.mp4) | `1728 × 1080`, `60.00 fps`, `H.264 High` (`yuv420p`), `10,190` frames, **`169.83 s`**, `71,405,103` bytes (`3,363,537 bps`) |
| Baseline raw MP4 (full bleed) | [selective_memory_baseline.mp4](file:///D:/Minor/friend_web_demo/video_production/raw/selective_memory_baseline.mp4) | `1728 × 1080`, `60.00 fps`, `H.264 High` (`yuv420p`), `2,224` frames, **`37.07 s`**, `14,586,812` bytes (`3,148,232 bps`) |
| Main contact sheet | [main_contact_sheet.jpg](file:///D:/Minor/friend_web_demo/video_production/review/main_contact_sheet.jpg) | `4×6` grid sampled every `8 s` with timestamps |
| Baseline contact sheet | [baseline_contact_sheet.jpg](file:///D:/Minor/friend_web_demo/video_production/review/baseline_contact_sheet.jpg) | `4×4` grid sampled every `2.5 s` with timestamps |
| CursorCam source runs | `video_production/runs/` | Original `video.mp4`, `poster.jpg`, `stills/`, `result.json`, `log.txt` preserved intact |

- **Failed Steps:** `0`
- **Skipped Steps:** `0`

---

## 2. Measured UI Values Observed Directly Inside the Rendered MP4s

### A. Main Recording (`selective_memory_main.mp4`)

| Phase & Key Frame | Mode & Change Metric | Key UI Metrics Verified in Recorded Stills |
| :--- | :--- | :--- |
| **Phase 01 — Injection** | Selective Memory ON | `21` frames ingested (`7` desk states + `2` simulated re-captures each); `7/21` model runs per photos, `7.3 s` model time saved, `0.2%` of relation pairs scored, `3` flickers blocked. |
| **Phase 02 — Frame 1** | `Full rebuild · first photo` | Model `2.1 s` (`Detector 1.7 s`, relation head `56 / 5,112 pairs · 378 ms`), `8` new objects, `20` relations added (`still-03-step-11.png`). |
| **Phase 03 — Frame 2** | `Reused from memory · 0.0% changed` | **Model skipped**; `Relations` tab shows green **`MEM`** badges on preserved relations (`still-05-step-21.png`). |
| **Phase 04 — Frame 4** | `Selective update · 10.3% changed` | Yellow `32×24` changed-cell heatmap over moved mug + book; detector `5.7 ms`, model `667 ms` (`589 ms` det + **`30 / 5,256 pairs · 56 ms`** rel); `7` unchanged, `1` updated, `1` new; `14` kept from memory, `4` re-confirmed, `2` added, `2` invalidated (`ENDED THIS FRAME`) (`still-06-step-26.png`). |
| **Phase 05 — Frame 10** | `Full rebuild · 86.3% changed` | Global change (`> 50%`) triggers full rebuild: detector `0.5 ms`, model `452 ms` (`391 ms` det + `42 / 6,480 pairs · 38 ms` rel), `ENDED THIS FRAME` closes `laptop_001` relations (`still-07-step-32.png`). |
| **Phase 06a — Frame 13** | `Selective update · 10.0% changed` | `Objects` tab shows **`book_001 HELD`** (`25%`, `seen in Frame 4–18`) (`step-39`). |
| **Phase 06b — Frame 19** | `Selective update · 5.5% changed` | Detector `0.3 ms`, model `326 ms`, **`missing: 1`**, **`0 / 5,550 pairs`**, `ENDED THIS FRAME: book_001 on workspace_surface_001`, plus Relationship Validity Timeline showing closed intervals (`still-10-step-47`). |
| **Phase 07 — Retrieval** | `History` scope | Query `"Where was the book last seen?"` returns **`From memory, last seen in Frame 18`** (`seq_001_frame_018`, `[333, 413, 751, 635]`); clicking **`Show in Frame 18`** highlights `book_001` (`33%`) (`still-11-step-52.png`, `still-12-step-57.png`). |
| **Phase 08 — Summary** | Selective KPIs | **`7/21`** model runs, **`7.3 s`** model time saved (KPI in this run), **`0.2%`** of relation pairs scored, **`3`** flickers blocked (`still-12-step-57.png`). |

### B. Baseline Comparison Recording (`selective_memory_baseline.mp4`)

| Aspect | Observed Baseline Result (`still-05-step-10.png`, `still-07-step-14.png`, `still-08-step-16.png`) |
| :--- | :--- |
| **Session Totals (21 frames)** | **`21/21`** model runs per photos, **`0 ms`** model time saved, **`100%`** of relation pairs scored, **`0`** flickers blocked. |
| **Frame 2 (`0.0% changed`)** | Forced **`FULL`** rebuild: detector `0.6 ms`, model `1.3 s` (`Detector 1.1 s`, relation head **`4,692 / 4,692 pairs · 219 ms`**), churning `updated: 7`, `new: 1`, `missing: 1`, `added: 2`, `invalidated: 4` (`ENDED THIS FRAME: cup_002 next to cup_001 ...`) + fragmented timeline bars. |

---

## 3. Visual QA Review (`main_contact_sheet.jpg`, `baseline_contact_sheet.jpg` & Stills)

- **Cursor & Click Ripples:** Pointer visibility, smooth travel, and click-ripple timing match target controls cleanly across both videos.
- **Full-Bleed Composition & Zooms:** `1728 × 1080` full-bleed layout maximizes UI legibility; `1.3–1.45×` auto-zooms frame KPIs, Decision Cards, `HELD`/`ENDED THIS FRAME`, Validity Timeline, and Query answers without cutting off surrounding context, returning to `1.0×` whenever the photo heatmap and card must appear together.
- **No Unwanted Artifacts:** Zero frozen frames, zero missed clicks, zero error modals, and zero SmolVLM download triggers.

Phase 3 raw recordings are complete and verified. Ready for your approval before starting Phase 4 (voiceover, captions, title cards, and Lemo-Opuscar editing).
