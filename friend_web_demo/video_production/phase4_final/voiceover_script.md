# Voiceover Script — Selective Scene-Graph Memory Research Demo

**Voice Engine:** Microsoft Edge Neural TTS (`en-GB-RyanNeural`, British Documentary RP)  
**Total Speech Duration:** `124.89 s` across 9 narration segments (`146.37 s` total timeline)  
**Music & Transition Score:** `55 Hz` Deep Space Atmospheric Drone (`atmospheric_drone_score.wav` at `0.076` gain — 80% of baseline mix level) + `2.0 s` Karplus-Strong Acoustic Guitar phase stingers (`guitar_phase_stinger_2s.wav`, `300 ms` pre-title lead)  
**Final Master Loudness:** `-14.3 LUFS` (`LRA: 4.1 LU`, `True Peak: -1.1 dBFS`)  
**Subtitles:** None (clean UI presentation per user request)

---

## Segment Cue Sheet & Spoken Narration

| Cue ID | Section / Phase Heading | Voice Window (`master_audio_ryan_v3.wav`) | Speech Dur | Spoken Text |
| :--- | :--- | :--- | :--- | :--- |
| `v00_opening` | Opening Title & Workspace Injection | `00:00.60 – 00:17.55` | `16.95 s` | *"This demonstration explores how a scene graph can retain useful workspace context across successive observations, without recomputing the entire graph every time a new image arrives. We stream 21 observations derived from 7 original desk states and simulated recaptures."* |
| `v01_initial` | `01 — INITIAL GRAPH BUILD` | `00:19.05 – 00:28.65` | `9.60 s` | *"The first observation builds the initial scene graph from scratch. This establishes the objects and relationships that subsequent observations can reuse."* |
| `v02_reuse` | `02 — REUSE STABLE CONTEXT` | `00:31.20 – 00:44.22` | `13.02 s` | *"When the next observation contains no meaningful visual change, the system reuses the stored scene graph. The expensive scene-graph inference step is skipped, while the 20 remembered relationships remain available."* |
| `v03_selective` | `03 — SELECTIVE UPDATES` | `00:46.35 – 00:58.76` | `12.41 s` | *"When a local change is detected, the system does not rebuild everything. It updates the affected objects and evaluates only the relevant relation pairs, preserving the unaffected part of the existing graph."* |
| `v04_full_rebuild` | `04 — GLOBAL CHANGE AND REBUILD` | `01:00.55 – 01:12.34` | `11.79 s` | *"When the change becomes global, selective updating is no longer appropriate. The system falls back to a full rebuild, creating a fresh scene graph for the substantially changed observation."* |
| `v05_temporal` | `05 — TEMPORAL MEMORY` | `01:14.70 – 01:32.91` | `18.21 s` | *"Memory also tracks detections over time. When temporarily missed in Frame 13, an object stays held in memory. In Frame 19, the book remains visually present, yet without a matching detection in the changed area, memory marks it missing and closes its prior relationship interval."* |
| `v06_retrieval` | `06 — NATURAL-LANGUAGE RETRIEVAL` | `01:37.80 – 01:51.36` | `13.56 s` | *"The stored scene history can also support natural-language retrieval. When asked \"Where was the book last seen?\", the system retrieves its 33% detection in Frame 18 from stored observation history and highlights that region."* |
| `v07_baseline` | `07 — BASELINE COMPARISON` | `01:54.65 – 02:10.42` | `15.77 s` | *"In baseline mode, the model runs on every observation: 21 of 21 runs and all relation pairs. With selective memory, it runs only when required: 7 runs, 0.2% of pairs scored, and 3 flickers blocked."* |
| `v08_closing` | Animated Closing Summary | `02:11.95 – 02:25.54` | `13.59 s` | *"The central idea is simple: reuse what remains stable, update what has changed, and rebuild when the scene changes substantially. This allows scene-graph memory to support more efficient temporal workspace understanding."* |

---

## Pronunciation Normalization & ASR Verification

In TTS generation (`gen_voiceover_ryan.py`), numerals and percentages were spelled out (`twenty-one`, `seven`, `thirty-three percent`, `zero point two percent`, `Frame eighteen`) for crisp British RP cadence. All 9 voice clips passed Whisper (`base.en`) verification via `core/tts/asr_check.py`.
