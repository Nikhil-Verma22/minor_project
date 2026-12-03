# Edit Notes — Phase 4 Master Assembly

**Final Video:** [selective_scene_graph_memory_final.mp4](file:///D:/Minor/friend_web_demo/video_production/phase4_final/selective_scene_graph_memory_final.mp4)  
**Resolution / Aspect / Frame Rate:** `1728 × 1080` (`16:10` CursorCam native layout, zero cropping), `60.00 fps` (`8,782` frames), **`146.37 s`** (`02:26.37`), `83,357,341` bytes (`4,556.1 kbps` total; H.264 High Profile, CRF 17 single-generation encode copied cleanly at `4,288.8 kbps` video)  
**Audio Master:** `AAC LC` stereo `48,000 Hz` @ `254.9 kbps` (~`256 kbps`), integrated loudness **`-14.3 LUFS`** (`LRA: 4.1 LU`, `True Peak: -1.1 dBFS`)  
**Voice & Music Mix:** `en-GB-RyanNeural` (British Documentary RP), `55 Hz` Deep Space Atmospheric Drone (`atmospheric_drone_score.wav` reduced to **80%** gain: `0.095 → 0.076`), and `9 × 2.0 s` Karplus-Strong Acoustic Guitar phase stingers (`guitar_phase_stinger_2s.wav` at `0.42` gain, `300 ms` pre-title lead)  
**Subtitles:** Removed (`no subtitles` on video and `subtitles.srt` archived to `phase4_build/subtitles_v2_archive.srt`) so lower UI panels remain unobstructed.  
**Slate Background Fix:** Removed the buggy `RGBA` line-draw grid in `make_grid_bg()` (which had leaked opaque `#ffffff` grid lines when alpha was dropped to `RGB`/`yuv420p`) and switched all cards to smooth dark obsidian `#090e18` + central ambient radial glow using `ImageDraw.Draw(..., "RGBA")` and `rgb24` encoding.  
**Cursor Rendering Fix:** Patched `ARROW_TILT_DEGREES = -48 → 0` in CursorCam `compositor.js` and re-rendered both captured runs at `cursor.size = 0.7` in [selective_memory_main.mp4](file:///D:/Minor/friend_web_demo/video_production/raw/selective_memory_main.mp4) and [selective_memory_baseline.mp4](file:///D:/Minor/friend_web_demo/video_production/raw/selective_memory_baseline.mp4).

---

## 1. Source Sections, Trims & Timeline Mapping (`build_phase4_v3.py`)

| Final Timeline | Clip / Card | Source File & Range | Speed / Trim Rationale |
| :--- | :--- | :--- | :--- |
| `00:00.00 – 00:04.50` | `00_title` Card | Procedural Dark Keynote (`1728×1080`) | Clean `#090e18` obsidian slate (`0.35 s` fade); introduces `SELECTIVE SCENE-GRAPH MEMORY` + dataset note (`21` observations = `7` desk states + simulated recaptures). |
| `00:04.50 – 00:18.50` | `00_inject` | `selective_memory_main.mp4` (`00:02.60 – 00:16.30`) | `13.7 s → 14.0 s` (`0.98×`); starts cleanly before zoom onto `Play desk demo`, shows click, `Comparing 21 frames`, and KPIs. |
| `00:18.50 – 00:30.60` | `01_initial` (`FULL` blue badge) | `selective_memory_main.mp4` (`00:19.10 – 00:31.00`) | `11.9 s → 12.1 s` (`0.98×`); trimmed past `19.0 s` load so `No frames selected` flash is eliminated; shows Frame 1 `Full rebuild`, `56 / 5,112 pairs`, `Objects 8`. |
| `00:30.60 – 00:45.80` | `02_reuse` (`REUSE` green badge) | `selective_memory_main.mp4` (`00:35.40 – 00:50.60`) | `15.2 s → 15.2 s` (`1.00×`); Frame 2 `Reused from memory · 0.0% changed`, `model skipped`, `Relations MEM`, clean return to `Memory`. |
| `00:45.80 – 01:00.00` | `03_selective` (`SELECTIVE` amber badge) | `selective_memory_main.mp4` (`00:54.50 – 01:08.40`) | `13.9 s → 14.2 s` (`0.98×`); trimmed past `54.4 s` load (`0.6 s` blank flash removed); yellow grid + `30 / 5,256 pairs` + `14 kept`. |
| `01:00.00 – 01:13.60` | `04_full_rebuild` (`FULL` blue badge) | `selective_memory_main.mp4` (`01:12.90 – 01:26.50`) | `13.6 s → 13.6 s` (`1.00×`); trimmed past `72.8 s` load (`No frames selected` removed); Frame 10 `Full rebuild · 86.3% changed`. |
| `01:13.60 – 01:23.10` | `05a_held` (`TEMPORAL` amber badge) | `selective_memory_main.mp4` (`01:48.00 – 01:57.50`) | `9.5 s → 9.5 s` (`1.00×`); clicks `Objects` and hovers `book_001 HELD` (`25%`). |
| `01:23.10 – 01:36.30` | `05b_missing` (`TEMPORAL` amber badge) | `selective_memory_main.mp4` (`02:04.20 – 02:17.40`) | `13.2 s → 13.2 s` (`1.00×`); Frame 19 (`missing: 1`, `ENDED THIS FRAME`) + full `RELATIONSHIP VALIDITY TIMELINE` scroll; voice timed right after cut-in. |
| `01:36.30 – 01:54.30` | `06_retrieval` (`RETRIEVAL` cyan badge) | `selective_memory_main.mp4` (`02:24.80 – 02:42.80`) | `18.0 s → 18.0 s` (`1.00×`); shows full `History` click → `"Where was the book last seen?"` typing → `Ask` → `Show in Frame 18` → Frame 18 `book_001 33%`. |
| `01:54.30 – 02:01.60` | `07a_base_kpi` + `07b_base_f2` | `selective_memory_baseline.mp4` (`00:14.40–00:17.00`, `00:25.20–00:29.70`) | Trimmed `07a_base_kpi` (`4.3 s → 2.8 s`) to remove `1.5 s` idle stall around `1:58`; `07b` (`4.5 s` at `1.00×`) smoothly zooms into `4,692 / 4,692 pairs`. |
| `02:01.60 – 02:05.80` | `07c_sel_kpi` | `selective_memory_main.mp4` (`02:45.20 – 02:48.60`) | `3.4 s → 4.2 s`; trimmed before `168.8 s` zoom-out snap so `7/21`, `0.2%`, `3` holds smoothly before transition. |
| `02:05.80 – 02:11.40` | `07_comparison` Slate | Procedural Dark Keynote (`1728×1080`) | Side-by-side comparison on clean grid-free `#090e18`; omits `model time saved` per discrepancy resolution. |
| `02:11.40 – 02:26.40` | `08_closing` Animated Schematic | Procedural Dark Keynote (`1728×1080` @ `60 fps`) | Clean grid-free obsidian slate; lifts title upward (`0.0–0.9 s`), reveals Change Gate Hub + 3 branches (`REUSE`, `SELECTIVE`, `FULL REBUILD`), and sweeps `F1..F21` timeline. |

---

## 2. Final Visual & Audio QA

- Verified full-res frames `verify_title.png`, `verify_comparison.png`, `verify_closing_mid.png`, and `verify_closing_end.png`: smooth obsidian dark slate, crisp `rgb24` alpha compositing, zero grid artifacts.
- Verified `audit_1_58_fixed.jpg` (`114.0 – 124.0 s`): removes the `1:58` extra static hold cleanly into Baseline Frame 2 and Selective KPIs (`-14.3 LUFS`, `LRA: 4.1 LU`, `True Peak: -1.1 dBFS`).
