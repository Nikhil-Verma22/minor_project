import json
import os
import subprocess

BUILD_DIR = r"D:\Minor\friend_web_demo\video_production\phase4_build"
AUDIO_DIR = os.path.join(BUILD_DIR, "audio_ryan")
os.makedirs(AUDIO_DIR, exist_ok=True)

EDGE_TTS = r"C:\Users\Lenovo\lemo-opuscar\.venv\Scripts\edge-tts.exe"
VOICE = "en-GB-RyanNeural"
RATE = "+0%"

LINES = [
    {
        "id": "v00_opening",
        "section": "Opening",
        "tts_text": (
            "This demonstration explores how a scene graph can retain useful workspace context "
            "across successive observations, without recomputing the entire graph every time a new image arrives. "
            "We stream twenty-one observations derived from seven original desk states and simulated recaptures."
        ),
    },
    {
        "id": "v01_initial",
        "section": "01 — INITIAL GRAPH BUILD",
        "tts_text": (
            "The first observation builds the initial scene graph from scratch. "
            "This establishes the objects and relationships that subsequent observations can reuse."
        ),
    },
    {
        "id": "v02_reuse",
        "section": "02 — REUSE STABLE CONTEXT",
        "tts_text": (
            "When the next observation contains no meaningful visual change, the system reuses the stored scene graph. "
            "The expensive scene-graph inference step is skipped, while the twenty remembered relationships remain available."
        ),
    },
    {
        "id": "v03_selective",
        "section": "03 — SELECTIVE UPDATES",
        "tts_text": (
            "When a local change is detected, the system does not rebuild everything. "
            "It updates the affected objects and evaluates only the relevant relation pairs, "
            "preserving the unaffected part of the existing graph."
        ),
    },
    {
        "id": "v04_full_rebuild",
        "section": "04 — GLOBAL CHANGE AND REBUILD",
        "tts_text": (
            "When the change becomes global, selective updating is no longer appropriate. "
            "The system falls back to a full rebuild, creating a fresh scene graph for the substantially changed observation."
        ),
    },
    {
        "id": "v05_temporal",
        "section": "05 — TEMPORAL MEMORY",
        "tts_text": (
            "Memory also tracks detections over time. When temporarily missed in Frame thirteen, an object stays held in memory. "
            "In Frame nineteen, the book remains visually present, yet without a matching detection in the changed area, "
            "memory marks it missing and closes its prior relationship interval."
        ),
    },
    {
        "id": "v06_retrieval",
        "section": "06 — NATURAL-LANGUAGE RETRIEVAL",
        "tts_text": (
            "The stored scene history can also support natural-language retrieval. "
            "When asked where the book was last seen, the system retrieves its thirty-three percent detection in Frame eighteen "
            "from stored observation history and highlights that region."
        ),
    },
    {
        "id": "v07_baseline",
        "section": "07 — BASELINE COMPARISON",
        "tts_text": (
            "In baseline mode, the model runs on every observation: twenty-one of twenty-one runs and all relation pairs. "
            "With selective memory, it runs only when required: seven runs, zero point two percent of pairs scored, and three flickers blocked."
        ),
    },
    {
        "id": "v08_closing",
        "section": "Closing",
        "tts_text": (
            "The central idea is simple: reuse what remains stable, update what has changed, "
            "and rebuild when the scene changes substantially. "
            "This allows scene-graph memory to support more efficient temporal workspace understanding."
        ),
    },
]

durations = {}
for item in LINES:
    lid = item["id"]
    mp3 = os.path.join(AUDIO_DIR, f"{lid}.mp3")
    vtt = os.path.join(AUDIO_DIR, f"{lid}.vtt")
    wav = os.path.join(AUDIO_DIR, f"{lid}.wav")

    subprocess.run(
        [
            EDGE_TTS,
            "--voice", VOICE,
            f"--rate={RATE}",
            "--text", item["tts_text"],
            "--write-media", mp3,
            "--write-subtitles", vtt,
        ],
        check=True,
    )

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", mp3,
            "-af", "silenceremove=start_periods=1:start_silence=0.04:start_threshold=-50dB",
            "-ar", "48000", "-ac", "2", wav,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )

    probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", wav],
        text=True,
    ).strip()
    dur = float(probe)
    durations[lid] = dur
    print(f"{lid:16s} | {dur:6.2f}s | {item['section']}")

with open(os.path.join(AUDIO_DIR, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump({"lines": LINES, "durations": durations, "voice": VOICE, "rate": RATE}, f, indent=2)

print(f"Total pure speech duration (RyanNeural): {sum(durations.values()):.2f}s")
