import json
import os
import subprocess
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = r"D:\Minor\friend_web_demo\video_production"
RAW_DIR = os.path.join(BASE_DIR, "raw")
BUILD_DIR = os.path.join(BASE_DIR, "phase4_build")
AUDIO_DIR = os.path.join(BUILD_DIR, "audio_ryan")
CLIPS_DIR = os.path.join(BUILD_DIR, "clips_v3")
CARDS_DIR = os.path.join(BUILD_DIR, "cards_v3")
FINAL_DIR = os.path.join(BASE_DIR, "phase4_final")

DRONE_WAV = r"D:\Minor\production_documentary\audio_ryan\atmospheric_drone_score.wav"
STINGER_WAV = r"D:\Minor\production_documentary\audio_ryan\guitar_phase_stinger_2s.wav"

os.makedirs(CLIPS_DIR, exist_ok=True)
os.makedirs(CARDS_DIR, exist_ok=True)
os.makedirs(FINAL_DIR, exist_ok=True)

MAIN_MP4 = os.path.join(RAW_DIR, "selective_memory_main.mp4")
BASE_MP4 = os.path.join(RAW_DIR, "selective_memory_baseline.mp4")

W, H = 1728, 1080
FPS = 60


def load_font(name, size):
    candidates = [
        rf"C:\Windows\Fonts\{name}",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONT_BOLD = load_font("segoeuib.ttf", 52)
FONT_BOLD_SM = load_font("segoeuib.ttf", 40)
FONT_SEMI = load_font("segoeuisb.ttf", 26)
FONT_REG = load_font("segoeui.ttf", 22)
FONT_SMALL = load_font("segoeui.ttf", 18)
FONT_MONO = load_font("consolab.ttf", 21)
FONT_MONO_SM = load_font("consola.ttf", 17)
FONT_CARD_NUM = load_font("segoeuib.ttf", 56)
FONT_CARD_HDR = load_font("segoeuib.ttf", 25)
FONT_CARD_LBL = load_font("segoeui.ttf", 21)
FONT_BADGE = load_font("segoeuib.ttf", 17)


def make_grid_bg():
    img = Image.new("RGBA", (W, H), (9, 14, 24, 255))
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    cx, cy = W // 2, H // 2
    for r in range(520, 40, -16):
        a = int(20 * (1 - r / 520) ** 2)
        gd.ellipse([cx - r, cy - int(r * 0.65), cx + r, cy + int(r * 0.65)], fill=(30, 58, 138, a))
    return Image.alpha_composite(img, glow).convert("RGB")


BASE_BG = make_grid_bg()


def ease_in_out(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def ease_out_cubic(x):
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def render_static_card_video(img, out_mp4, dur, fade_in=0.35, fade_out=0.35):
    png_path = out_mp4.replace(".mp4", ".png")
    img.convert("RGB").save(png_path)
    vf = (
        f"scale={W}:{H},format=yuv420p,"
        f"fade=t=in:st=0:d={fade_in:.2f}:color=#090e18,"
        f"fade=t=out:st={max(0.1, dur - fade_out):.2f}:d={fade_out:.2f}:color=#090e18"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loop", "1", "-framerate", str(FPS), "-i", png_path,
            "-t", f"{dur:.3f}", "-vf", vf,
            "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-profile:v", "high", "-pix_fmt", "yuv420p",
            out_mp4,
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )


def build_title_card(title, subtitle, meta, out_mp4, dur=4.5, accent=(56, 189, 248)):
    img = BASE_BG.copy()
    draw = ImageDraw.Draw(img, "RGBA")
    cx, cy = W // 2, H // 2 - 20
    draw.rectangle([cx - 48, cy - 110, cx + 48, cy - 106], fill=accent + (235,))
    tb = draw.textbbox((0, 0), title, font=FONT_BOLD)
    draw.text((cx - (tb[2] - tb[0]) // 2, cy - 75), title, font=FONT_BOLD, fill=(248, 250, 252, 255))

    sb = draw.textbbox((0, 0), subtitle, font=FONT_SEMI)
    draw.text((cx - (sb[2] - sb[0]) // 2, cy + 5), subtitle, font=FONT_SEMI, fill=(148, 163, 184, 255))

    if meta:
        mb = draw.textbbox((0, 0), meta, font=FONT_MONO)
        mw = mb[2] - mb[0]
        draw.rounded_rectangle([cx - mw // 2 - 22, cy + 88, cx + mw // 2 + 22, cy + 128], radius=8,
                               fill=(15, 23, 42, 200), outline=(51, 65, 85, 220), width=1)
        draw.text((cx - mw // 2, cy + 97), meta, font=FONT_MONO, fill=(186, 230, 253, 240))

    render_static_card_video(img, out_mp4, dur)


def build_comparison_card(out_mp4, dur):
    img = BASE_BG.copy()
    draw = ImageDraw.Draw(img, "RGBA")
    cx = W // 2

    hdr = "07 — BASELINE COMPARISON"
    hb = draw.textbbox((0, 0), hdr, font=FONT_MONO)
    draw.text((cx - (hb[2] - hb[0]) // 2, 130), hdr, font=FONT_MONO, fill=(148, 163, 184, 240))

    title = "21 Desk Observations · Selective Memory vs. Baseline"
    f_hdr = load_font("segoeuib.ttf", 36)
    tb = draw.textbbox((0, 0), title, font=f_hdr)
    draw.text((cx - (tb[2] - tb[0]) // 2, 175), title, font=f_hdr, fill=(248, 250, 252, 255))

    sub = "Seven original workspace states plus simulated recaptures · REACT++ (WebGPU)"
    sb = draw.textbbox((0, 0), sub, font=FONT_REG)
    draw.text((cx - (sb[2] - sb[0]) // 2, 228), sub, font=FONT_REG, fill=(148, 163, 184, 220))

    cards = [
        {
            "x": 214, "w": 620, "title": "SELECTIVE MEMORY", "accent": (52, 211, 153),
            "tag": "Change gate + pair-filtered relation head",
            "rows": [
                ("7 / 21", "model runs per photos"),
                ("0.2%", "of relation pairs scored"),
                ("3", "flickers blocked"),
            ],
        },
        {
            "x": 894, "w": 620, "title": "BASELINE", "accent": (96, 165, 250),
            "tag": "Full recomputation on every observation",
            "rows": [
                ("21 / 21", "model runs per photos"),
                ("100%", "of relation pairs scored"),
                ("0", "flickers blocked"),
            ],
        },
    ]

    for c in cards:
        x1, y1, x2, y2 = c["x"], 300, c["x"] + c["w"], 840
        draw.rounded_rectangle([x1, y1, x2, y2], radius=16, fill=(15, 23, 42, 230), outline=(51, 65, 85, 240), width=2)
        draw.rectangle([x1 + 28, y1 + 28, x1 + 34, y1 + 66], fill=c["accent"] + (255,))
        draw.text((x1 + 52, y1 + 28), c["title"], font=FONT_CARD_HDR, fill=(248, 250, 252, 255))
        draw.text((x1 + 52, y1 + 66), c["tag"], font=FONT_SMALL, fill=(148, 163, 184, 230))
        draw.line([(x1 + 28, y1 + 112), (x2 - 28, y1 + 112)], fill=(30, 41, 59, 255), width=2)

        ry = y1 + 140
        for val, lbl in c["rows"]:
            draw.rounded_rectangle([x1 + 28, ry, x2 - 28, ry + 112], radius=10, fill=(9, 14, 24, 230), outline=(30, 41, 59, 220), width=1)
            draw.text((x1 + 52, ry + 16), val, font=FONT_CARD_NUM, fill=c["accent"] + (255,) if c["title"] == "SELECTIVE MEMORY" else (226, 232, 240, 255))
            draw.text((x1 + 280, ry + 38), lbl, font=FONT_CARD_LBL, fill=(203, 213, 225, 240))
            ry += 132

    render_static_card_video(img, out_mp4, dur, fade_in=0.22, fade_out=0.28)


def build_animated_closing_card(out_mp4, dur):
    """
    Renders a smooth 60fps animated closing schematic synced to v08_closing (t_voice_on = 0.55s):
      0.00-0.90s: Title lifts smoothly from y=390 to y=105
      0.85-1.35s: Change Gate Hub fades in cleanly after title clears center band
      1.10-1.55s: Three branch outlines fade in
      1.65-9.00s: REUSE -> SELECTIVE -> FULL REBUILD branches illuminate in sync with speech
      8.90-13.5s: Temporal Scene-Graph Continuity Strip sweeps F1..F21
    """
    total_frames = int(round(dur * FPS))
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-profile:v", "high", "-pix_fmt", "yuv420p", out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    title = "SELECTIVE SCENE-GRAPH MEMORY"
    subtitle = "Reuse stable context · Update local changes · Rebuild on global shifts"
    cx = W // 2

    tmp_draw = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    tb = tmp_draw.textbbox((0, 0), title, font=FONT_BOLD_SM)
    tw = tb[2] - tb[0]
    sb = tmp_draw.textbbox((0, 0), subtitle, font=FONT_REG)
    sw = sb[2] - sb[0]

    branches = [
        {
            "x": 164, "w": 430, "color": (52, 211, 153), "t_in": 1.65, "t_peak": 2.9,
            "badge": "REUSE", "thresh": "Changed Ratio  ρ < 1%",
            "head": "Skip SGG Model",
            "desc": "Carry remembered objects &\nrelationships forward cleanly",
        },
        {
            "x": 649, "w": 430, "color": (245, 158, 11), "t_in": 3.90, "t_peak": 5.1,
            "badge": "SELECTIVE", "thresh": "Changed Ratio  1% <= ρ <= 50%",
            "head": "Update Dirty Regions",
            "desc": "Re-evaluate affected pairs;\npreserve stable graph context",
        },
        {
            "x": 1134, "w": 430, "color": (96, 165, 250), "t_in": 6.20, "t_peak": 7.6,
            "badge": "FULL REBUILD", "thresh": "Changed Ratio  ρ > 50%",
            "head": "Refresh Full Graph",
            "desc": "Trigger complete rebuild on\nsubstantial global changes",
        },
    ]

    tl_nodes = [
        ("F1", "Full", (96, 165, 250)),
        ("F2–3", "Reuse", (52, 211, 153)),
        ("F4", "Selective", (245, 158, 11)),
        ("F10", "Full", (96, 165, 250)),
        ("F13", "Held", (245, 158, 11)),
        ("F18", "Retrieve", (56, 189, 248)),
        ("F21", "Reuse", (52, 211, 153)),
    ]

    f_branch_hdr = load_font("segoeuib.ttf", 24)
    f_branch_sub = load_font("segoeui.ttf", 19)
    f_tl_lbl = load_font("segoeuib.ttf", 16)
    f_tl_sub = load_font("segoeui.ttf", 15)

    for fi in range(total_frames):
        t = fi / FPS
        frame = BASE_BG.copy()
        draw = ImageDraw.Draw(frame, "RGBA")

        master_alpha = 1.0
        if t < 0.25:
            master_alpha = t / 0.25
        elif t > dur - 0.45:
            master_alpha = max(0.0, (dur - t) / 0.45)

        lift = ease_in_out(min(1.0, t / 0.90))
        title_y = int(round(390 - 285 * lift))
        bar_y = title_y - 26

        draw.rectangle([cx - 42, bar_y, cx + 42, bar_y + 4], fill=(56, 189, 248, int(235 * master_alpha)))
        draw.text((cx - tw // 2, title_y), title, font=FONT_BOLD_SM, fill=(248, 250, 252, int(255 * master_alpha)))
        draw.text((cx - sw // 2, title_y + 56), subtitle, font=FONT_REG, fill=(148, 163, 184, int(240 * master_alpha)))

        hub_a = ease_out_cubic((t - 0.85) / 0.45) * master_alpha
        if hub_a > 0.02:
            hub_txt = "LIGHTWEIGHT CHANGE DETECTOR (160 px RGB SIGNATURE)"
            hb = draw.textbbox((0, 0), hub_txt, font=FONT_MONO_SM)
            hw = hb[2] - hb[0]
            hx1, hy1, hx2, hy2 = cx - hw // 2 - 24, 232, cx + hw // 2 + 24, 268
            draw.rounded_rectangle([hx1, hy1, hx2, hy2], radius=8,
                                   fill=(15, 23, 42, int(230 * hub_a)),
                                   outline=(56, 189, 248, int(180 * hub_a)), width=1)
            draw.text((cx - hw // 2, hy1 + 9), hub_txt, font=FONT_MONO_SM, fill=(186, 230, 253, int(245 * hub_a)))
            draw.line([(cx, hy2), (cx, 304)], fill=(71, 85, 105, int(210 * hub_a)), width=2)
            draw.line([(379, 304), (1349, 304)], fill=(71, 85, 105, int(210 * hub_a)), width=2)

        branch_base = ease_out_cubic((t - 1.10) / 0.45)
        if branch_base > 0.02:
            for b in branches:
                bx1, by1, bx2, by2 = b["x"], 344, b["x"] + b["w"], 608
                bcx = (bx1 + bx2) // 2
                prog = ease_out_cubic((t - b["t_in"]) / 0.55)
                card_a = branch_base * max(0.28, prog) * master_alpha
                dist_peak = abs(t - b["t_peak"])
                glow = max(0.0, 1.0 - dist_peak / 1.4) if t >= b["t_in"] else 0.0

                draw.line([(bcx, 304), (bcx, by1)], fill=b["color"] + (int(220 * card_a),), width=2)

                border_alpha = int(branch_base * (110 + 145 * prog) * master_alpha)
                fill_alpha = int(branch_base * (145 + 85 * prog + 20 * glow) * master_alpha)
                draw.rounded_rectangle([bx1, by1, bx2, by2], radius=14,
                                       fill=(14, 21, 35, min(255, fill_alpha)),
                                       outline=b["color"] + (min(255, border_alpha),),
                                       width=3 if glow > 0.35 else 2)

                draw.rectangle([bx1 + 24, by1 + 24, bx1 + 30, by1 + 56], fill=b["color"] + (int(255 * card_a),))
                draw.text((bx1 + 44, by1 + 24), b["badge"], font=FONT_MONO, fill=b["color"] + (int(255 * card_a),))
                draw.text((bx1 + 24, by1 + 72), b["thresh"], font=FONT_MONO_SM, fill=(148, 163, 184, int(235 * card_a)))
                draw.line([(bx1 + 24, by1 + 104), (bx2 - 24, by1 + 104)], fill=(30, 41, 59, int(255 * card_a)), width=1)
                draw.text((bx1 + 24, by1 + 122), b["head"], font=f_branch_hdr, fill=(248, 250, 252, int(255 * card_a)))
                draw.multiline_text((bx1 + 24, by1 + 162), b["desc"], font=f_branch_sub,
                                    fill=(203, 213, 225, int(240 * card_a)), spacing=6)

        tl_a = ease_out_cubic((t - 8.90) / 0.65) * master_alpha
        if tl_a > 0.02:
            strip_y1, strip_y2 = 668, 824
            draw.rounded_rectangle([164, strip_y1, 1564, strip_y2], radius=14,
                                   fill=(12, 18, 30, int(225 * tl_a)),
                                   outline=(51, 65, 85, int(220 * tl_a)), width=2)
            lbl_hdr = "TEMPORAL SCENE-GRAPH CONTINUITY ACROSS 21 OBSERVATIONS"
            draw.text((196, strip_y1 + 20), lbl_hdr, font=FONT_MONO_SM, fill=(148, 163, 184, int(240 * tl_a)))

            sweep = ease_in_out((t - 9.20) / 3.20)
            track_x0, track_x1 = 230, 1498
            track_y = strip_y1 + 88
            draw.line([(track_x0, track_y), (track_x1, track_y)], fill=(51, 65, 85, int(230 * tl_a)), width=3)
            cur_x = int(track_x0 + (track_x1 - track_x0) * sweep)
            draw.line([(track_x0, track_y), (cur_x, track_y)], fill=(56, 189, 248, int(240 * tl_a)), width=4)

            n_nodes = len(tl_nodes)
            for ni, (nf, nmode, ncol) in enumerate(tl_nodes):
                nx = int(track_x0 + (track_x1 - track_x0) * (ni / (n_nodes - 1)))
                reached = 1.0 if cur_x >= nx - 8 else 0.28
                na = tl_a * reached
                r_dot = 11 if cur_x >= nx - 8 else 8
                draw.ellipse([nx - r_dot, track_y - r_dot, nx + r_dot, track_y + r_dot],
                             fill=ncol + (int(255 * na),), outline=(15, 23, 42, int(255 * tl_a)), width=2)
                nb = draw.textbbox((0, 0), nf, font=f_tl_lbl)
                draw.text((nx - (nb[2] - nb[0]) // 2, track_y + 18), nf, font=f_tl_lbl, fill=(241, 245, 249, int(255 * na)))
                msb = draw.textbbox((0, 0), nmode, font=f_tl_sub)
                draw.text((nx - (msb[2] - msb[0]) // 2, track_y + 40), nmode, font=f_tl_sub, fill=ncol + (int(240 * na),))

        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    proc.wait()
    print(f"Rendered animated closing card: {os.path.basename(out_mp4)} ({dur:.2f}s)")


def make_phase_badge_png(label, accent_rgb, out_png):
    tb = ImageDraw.Draw(Image.new("RGBA", (10, 10))).textbbox((0, 0), label, font=FONT_BADGE)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    pw, ph = tw + 34, 34
    img = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([0, 0, pw - 1, ph - 1], radius=7, fill=(10, 15, 26, 225), outline=(71, 85, 105, 190), width=1)
    draw.rectangle([1, 5, 6, ph - 6], fill=accent_rgb + (255,))
    draw.text((17, (ph - th) // 2 - 2), label, font=FONT_BADGE, fill=(241, 245, 249, 255))
    img.save(out_png)
    return pw, ph


def cut_app_clip(src_mp4, start_s, end_s, out_dur, out_mp4, badge_text=None, badge_accent=(56, 189, 248)):
    src_dur = end_s - start_s
    pts_factor = out_dur / src_dur
    inputs = ["-ss", f"{start_s:.3f}", "-t", f"{src_dur:.3f}", "-i", src_mp4]
    if badge_text:
        badge_png = out_mp4.replace(".mp4", "_badge.png")
        make_phase_badge_png(badge_text, badge_accent, badge_png)
        inputs.extend(["-i", badge_png])
        fc = (
            f"[0:v]setpts={pts_factor:.6f}*PTS,fps={FPS},scale={W}:{H}:flags=lanczos[v0];"
            f"[v0][1:v]overlay=20:{H - 80}:enable='between(t,0.18,{out_dur - 0.12:.2f})'[vout]"
        )
        cmd = ["ffmpeg", "-y"] + inputs + [
            "-filter_complex", fc, "-map", "[vout]", "-t", f"{out_dur:.3f}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-profile:v", "high", "-pix_fmt", "yuv420p", out_mp4,
        ]
    else:
        vf = f"setpts={pts_factor:.6f}*PTS,fps={FPS},scale={W}:{H}:flags=lanczos"
        cmd = ["ffmpeg", "-y"] + inputs + [
            "-vf", vf, "-t", f"{out_dur:.3f}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-profile:v", "high", "-pix_fmt", "yuv420p", out_mp4,
        ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    print(f"Rendered clip {os.path.basename(out_mp4)} ({src_s_str(start_s)}..{src_s_str(end_s)}, {src_dur:.2f}s -> {out_dur:.2f}s)")


def src_s_str(sec):
    return f"{sec:.1f}s"


def run_assembly():
    with open(os.path.join(AUDIO_DIR, "manifest.json"), "r", encoding="utf-8") as f:
        durations = json.load(f)["durations"]

    BLUE = (96, 165, 250)
    GREEN = (52, 211, 153)
    AMBER = (245, 158, 11)
    CYAN = (56, 189, 248)
    SLATE = (148, 163, 184)

    print("Building title, comparison, and animated closing cards...")
    build_title_card(
        "SELECTIVE SCENE-GRAPH MEMORY",
        "Object retrieval in dynamic workspace environments",
        "21 Desk Observations (7 Original States + Simulated Recaptures) · WebGPU",
        os.path.join(CARDS_DIR, "00_title.mp4"),
        dur=4.5,
    )
    build_comparison_card(os.path.join(CARDS_DIR, "07_comparison.mp4"), dur=5.6)
    build_animated_closing_card(os.path.join(CARDS_DIR, "08_closing.mp4"), dur=15.0)

    # Micro-audited trims: zero blank flashes, calm 1.00x natural speed, complete typing & click transitions
    cut_app_clip(MAIN_MP4, 2.6, 16.3, 14.0, os.path.join(CLIPS_DIR, "00_inject.mp4"))
    cut_app_clip(MAIN_MP4, 19.1, 31.0, 12.1, os.path.join(CLIPS_DIR, "01_initial.mp4"), "01 — INITIAL GRAPH BUILD", BLUE)
    cut_app_clip(MAIN_MP4, 35.4, 50.6, 15.2, os.path.join(CLIPS_DIR, "02_reuse.mp4"), "02 — REUSE STABLE CONTEXT", GREEN)
    cut_app_clip(MAIN_MP4, 54.5, 68.4, 14.2, os.path.join(CLIPS_DIR, "03_selective.mp4"), "03 — SELECTIVE UPDATES", AMBER)
    cut_app_clip(MAIN_MP4, 72.9, 86.5, 13.6, os.path.join(CLIPS_DIR, "04_full_rebuild.mp4"), "04 — GLOBAL CHANGE AND REBUILD", BLUE)
    cut_app_clip(MAIN_MP4, 108.0, 117.5, 9.5, os.path.join(CLIPS_DIR, "05a_held.mp4"), "05 — TEMPORAL MEMORY", AMBER)
    cut_app_clip(MAIN_MP4, 124.2, 137.4, 13.2, os.path.join(CLIPS_DIR, "05b_missing.mp4"), "05 — TEMPORAL MEMORY", AMBER)
    cut_app_clip(MAIN_MP4, 144.8, 162.8, 18.0, os.path.join(CLIPS_DIR, "06_retrieval.mp4"), "06 — NATURAL-LANGUAGE RETRIEVAL", CYAN)

    cut_app_clip(BASE_MP4, 14.4, 17.0, 2.8, os.path.join(CLIPS_DIR, "07a_base_kpi.mp4"), "07 — BASELINE COMPARISON", SLATE)
    cut_app_clip(BASE_MP4, 25.2, 29.7, 4.5, os.path.join(CLIPS_DIR, "07b_base_f2.mp4"), "07 — BASELINE COMPARISON", SLATE)
    cut_app_clip(MAIN_MP4, 165.2, 168.6, 4.2, os.path.join(CLIPS_DIR, "07c_sel_kpi.mp4"), "07 — BASELINE COMPARISON", GREEN)

    timeline = [
        ("00_title", os.path.join(CARDS_DIR, "00_title.mp4"), 4.5),
        ("00_inject", os.path.join(CLIPS_DIR, "00_inject.mp4"), 14.0),
        ("01_initial", os.path.join(CLIPS_DIR, "01_initial.mp4"), 12.1),
        ("02_reuse", os.path.join(CLIPS_DIR, "02_reuse.mp4"), 15.2),
        ("03_selective", os.path.join(CLIPS_DIR, "03_selective.mp4"), 14.2),
        ("04_full_rebuild", os.path.join(CLIPS_DIR, "04_full_rebuild.mp4"), 13.6),
        ("05a_held", os.path.join(CLIPS_DIR, "05a_held.mp4"), 9.5),
        ("05b_missing", os.path.join(CLIPS_DIR, "05b_missing.mp4"), 13.2),
        ("06_retrieval", os.path.join(CLIPS_DIR, "06_retrieval.mp4"), 18.0),
        ("07a_base_kpi", os.path.join(CLIPS_DIR, "07a_base_kpi.mp4"), 2.8),
        ("07b_base_f2", os.path.join(CLIPS_DIR, "07b_base_f2.mp4"), 4.5),
        ("07c_sel_kpi", os.path.join(CLIPS_DIR, "07c_sel_kpi.mp4"), 4.2),
        ("07_comparison", os.path.join(CARDS_DIR, "07_comparison.mp4"), 5.6),
        ("08_closing", os.path.join(CARDS_DIR, "08_closing.mp4"), 15.0),
    ]

    starts = {}
    t_cur = 0.0
    for name, _, dur in timeline:
        starts[name] = t_cur
        t_cur += dur
    total_dur = t_cur
    print(f"Total timeline duration: {total_dur:.2f}s ({total_dur / 60:.2f} min)")

    # Voice schedule carefully aligned to visual landmarks:
    # - v05_temporal: +1.10s so "In Frame 19..." (+8.54s = +9.64s) hits RIGHT AFTER 05b_missing enters (+9.50s)
    # - v06_retrieval: +1.50s so "When asked..." (+4.46s = +5.96s) hits as typing completes & Ask is clicked, "retrieves Frame 18" hits on Show in Frame 18
    # - v07_baseline: +0.90s so "With selective memory..." (+7.41s = +8.31s) transitions with 07c_sel_kpi (+8.50s)
    voice_schedule = [
        ("v00_opening", starts["00_title"] + 0.60),
        ("v01_initial", starts["01_initial"] + 0.55),
        ("v02_reuse", starts["02_reuse"] + 0.60),
        ("v03_selective", starts["03_selective"] + 0.55),
        ("v04_full_rebuild", starts["04_full_rebuild"] + 0.55),
        ("v05_temporal", starts["05a_held"] + 1.10),
        ("v06_retrieval", starts["06_retrieval"] + 1.50),
        ("v07_baseline", starts["07a_base_kpi"] + 0.35),
        ("v08_closing", starts["08_closing"] + 0.55),
    ]

    for idx, (vid, t_on) in enumerate(voice_schedule):
        t_off = t_on + durations[vid]
        next_on = voice_schedule[idx + 1][1] if idx + 1 < len(voice_schedule) else total_dur
        gap = next_on - t_off
        print(f"  {vid:16s}: {t_on:6.2f}s -> {t_off:6.2f}s (gap: {gap:.2f}s)")
        assert gap >= 0.40, f"Tight/overlapping gap on {vid}: {gap}"

    # Guitar phase stingers with 300ms pre-title lead
    stingers = [
        starts["00_title"],
        starts["01_initial"] - 0.30,
        starts["02_reuse"] - 0.30,
        starts["03_selective"] - 0.30,
        starts["04_full_rebuild"] - 0.30,
        starts["05a_held"] - 0.30,
        starts["06_retrieval"] - 0.30,
        starts["07a_base_kpi"] - 0.30,
        starts["08_closing"] - 0.30,
    ]

    # Concat silent 1st-gen CRF 17 video
    concat_txt = os.path.join(BUILD_DIR, "concat_v3.txt")
    with open(concat_txt, "w", encoding="utf-8") as f:
        for _, path, _ in timeline:
            f.write(f"file '{path.replace(chr(92), '/')}'\n")

    raw_video = os.path.join(BUILD_DIR, "video_concat_v3.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt, "-c", "copy", raw_video],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )

    # Audio mix: 55 Hz Deep Space Drone + en-GB-RyanNeural + 2.0s Karplus-Strong guitar stingers
    amix_inputs = ["-i", DRONE_WAV]
    filters = [f"[0:a]atrim=0:{total_dur:.3f},afade=t=in:st=0:d=1.2,afade=t=out:st={total_dur - 1.5:.3f}:d=1.5,volume=0.076[bg];"]
    tags = ["[bg]"]
    idx_in = 1

    for vid, t_on in voice_schedule:
        amix_inputs.extend(["-i", os.path.join(AUDIO_DIR, f"{vid}.wav")])
        delay_ms = int(round(t_on * 1000))
        filters.append(f"[{idx_in}:a]acompressor=threshold=-20dB:ratio=2.4:attack=10:release=120,adelay={delay_ms}|{delay_ms},volume=1.0[v{idx_in}];")
        tags.append(f"[v{idx_in}]")
        idx_in += 1

    for si, st_t in enumerate(stingers):
        amix_inputs.extend(["-i", STINGER_WAV])
        delay_ms = max(0, int(round(st_t * 1000)))
        filters.append(f"[{idx_in}:a]adelay={delay_ms}|{delay_ms},volume=0.42[s{si}];")
        tags.append(f"[s{si}]")
        idx_in += 1

    fc_audio = "".join(filters) + f"{''.join(tags)}amix=inputs={idx_in}:duration=first:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11[aout]"
    mix_wav = os.path.join(BUILD_DIR, "master_audio_ryan_v3.wav")
    subprocess.run(
        ["ffmpeg", "-y"] + amix_inputs + ["-filter_complex", fc_audio, "-map", "[aout]", "-ar", "48000", "-ac", "2", mix_wav],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    print("Master Ryan + Drone + Guitar audio mix complete:", mix_wav)

    # No subtitles: pure lossless copy of 1st-gen CRF 17 video + AAC 256k 48kHz audio!
    final_mp4 = os.path.join(FINAL_DIR, "selective_scene_graph_memory_final.mp4")
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", raw_video, "-i", mix_wav,
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "256k", "-ar", "48000",
            "-movflags", "+faststart", "-shortest", final_mp4,
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    print("Final v3 MP4 rendered (no subtitles):", final_mp4)
    with open(os.path.join(BUILD_DIR, "timeline_meta_v3.json"), "w", encoding="utf-8") as f:
        json.dump({
            "timeline": timeline, "starts": starts, "voice_schedule": voice_schedule,
            "stingers": stingers, "total_dur": total_dur,
        }, f, indent=2)


if __name__ == "__main__":
    run_assembly()
