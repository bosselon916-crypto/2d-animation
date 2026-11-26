#!/usr/bin/env python3
"""
Upgraded 16:9 (1920x1080, 30 FPS) 2.5D Historical Map Animation Engine.
Fixes:
- Loads custom AI-generated RGBA sprites from assets/sprites/<id>.png or <role>_<prop>.png
- Loads custom 16:9 AI keyframes from assets/keyframes/<scene_id>.png (+ optional _mask.png for TELEA inpainting)
- Fixes overhead callout tracking (accounts for camera pan_x/pan_y and spring-pop scale)
- Adds --require-keyframes flag to prevent silent fallback to basic OpenCV polygons
- Keeps full compatibility with existing scene_config.json and GitHub Actions workflow
"""

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 1920, 1080
CANVAS_W, CANVAS_H = 2400, 1350


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def spring_pop_scale(elapsed: float, duration: float = 0.36) -> float:
    """Spring-bounce pop-in: 0.0 -> 1.15 -> 1.0."""
    if elapsed < 0.0:
        return 0.0
    if elapsed >= duration:
        return 1.0
    t = elapsed / duration
    if t < 0.65:
        return 1.15 * smoothstep(t / 0.65)
    return 1.15 - 0.15 * smoothstep((t - 0.65) / 0.35)


def load_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


FONT_CAPTION = load_font(36)
FONT_CALLOUT = load_font(28)
FONT_VHS = load_font(56)


def inpaint_background_behind_masks(bg_bgr: np.ndarray, masks: List[np.ndarray]) -> np.ndarray:
    """Use OpenCV TELEA inpainting to cleanly reconstruct background behind extracted sprite regions."""
    if not masks:
        return bg_bgr
    combined = np.zeros(bg_bgr.shape[:2], dtype=np.uint8)
    for m in masks:
        if m.shape[:2] == combined.shape:
            combined = cv2.bitwise_or(combined, m)
    if np.any(combined > 0):
        return cv2.inpaint(bg_bgr, combined, 5, cv2.INPAINT_TELEA)
    return bg_bgr


def _parchment_base(w: int, h: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[:, :] = (178, 214, 232)
    noise_low = rng.normal(0, 12, (h // 16, w // 16)).astype(np.float32)
    noise_low = cv2.resize(noise_low, (w, h), interpolation=cv2.INTER_CUBIC)
    noise_hi = rng.normal(0, 4, (h // 4, w // 4)).astype(np.float32)
    noise_hi = cv2.resize(noise_hi, (w, h), interpolation=cv2.INTER_LINEAR)
    for c in range(3):
        base[:, :, c] += noise_low + noise_hi
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt(((xx - w / 2) / (w * 0.6)) ** 2 + ((yy - h / 2) / (h * 0.6)) ** 2)
    vig = np.clip(1.0 - 0.25 * (dist ** 2), 0.65, 1.0)
    base *= vig[:, :, None]
    return np.clip(base, 0, 255).astype(np.uint8)


def _draw_relief_landmass(canvas: np.ndarray, poly_pts: np.ndarray, territory_bgr: Tuple[int, int, int], seed: int) -> None:
    h, w = canvas.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [poly_pts], 255)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    max_d = max(float(dist.max()), 1.0)
    elev = np.clip(dist / max_d, 0.0, 1.0)
    rng = np.random.default_rng(seed + 7)
    ridge = rng.normal(0, 0.22, (h // 24, w // 24)).astype(np.float32)
    ridge = cv2.resize(ridge, (w, h), interpolation=cv2.INTER_CUBIC)
    elev = np.clip(elev + ridge * (mask > 0), 0.0, 1.2)
    gx = cv2.Sobel(elev, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(elev, cv2.CV_32F, 0, 1, ksize=5)
    shade = np.clip(1.0 - 0.55 * gx - 0.55 * gy, 0.62, 1.32)
    land = np.zeros_like(canvas, dtype=np.float32)
    land[:, :] = territory_bgr
    land *= shade[:, :, None]
    shadow_mask = cv2.GaussianBlur(mask, (21, 21), 8)
    alpha_s = (shadow_mask.astype(np.float32) / 255.0) * 0.28 * (1.0 - (mask > 0).astype(np.float32))
    canvas[:] = np.clip(
        canvas.astype(np.float32) * (1.0 - alpha_s[:, :, None]) + np.array([90, 105, 120]) * alpha_s[:, :, None],
        0, 255
    ).astype(np.uint8)
    m_bool = mask > 0
    canvas[m_bool] = np.clip(land[m_bool], 0, 255).astype(np.uint8)
    cv2.polylines(canvas, [poly_pts], True, (75, 62, 48), 3, cv2.LINE_AA)


def generate_scene_background(scene: Dict, require_keyframes: bool = False) -> np.ndarray:
    """Load AI-generated 16:9 keyframe from assets/keyframes/<scene_id>.png (or fallback if allowed)."""
    sid = scene["scene_id"]
    custom_path = os.path.join("assets", "keyframes", f"{sid}.png")
    if os.path.exists(custom_path):
        img = cv2.imread(custom_path)
        if img is not None:
            img = cv2.resize(img, (CANVAS_W, CANVAS_H), interpolation=cv2.INTER_LANCZOS4)
            mask_path = os.path.join("assets", "keyframes", f"{sid}_mask.png")
            if os.path.exists(mask_path):
                m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if m is not None:
                    m = cv2.resize(m, (CANVAS_W, CANVAS_H), interpolation=cv2.INTER_NEAREST)
                    img = inpaint_background_behind_masks(img, [m])
            return img

    if require_keyframes:
        raise FileNotFoundError(
            f"Missing AI keyframe: {custom_path}. Generate 16:9 keyframes first or omit --require-keyframes."
        )

    seed = sum(ord(c) for c in sid)
    mode = scene.get("mode", "Mode_A_ReliefMap")
    region = scene.get("region", "mediterranean")

    if mode == "Mode_B_Diorama":
        bg = _parchment_base(CANVAS_W, CANVAS_H, seed)
        for y in range(int(CANVAS_H * 0.58)):
            t = y / (CANVAS_H * 0.58)
            bg[y, :] = (int(225 - 30 * t), int(215 - 20 * t), int(195 - 10 * t))
        hill1 = np.array([[0, 780], [320, 620], [720, 700], [1180, 580], [1680, 670], [2100, 600], [2400, 720], [2400, 1350], [0, 1350]], np.int32)
        cv2.fillPoly(bg, [hill1], (150, 175, 165))
        cv2.polylines(bg, [hill1], False, (90, 105, 95), 3, cv2.LINE_AA)
        stage_y = int(CANVAS_H * 0.66)
        cv2.rectangle(bg, (0, stage_y), (CANVAS_W, CANVAS_H), (145, 180, 205), -1)
        cv2.line(bg, (0, stage_y), (CANVAS_W, stage_y), (80, 70, 55), 4)
        return bg

    bg = _parchment_base(CANVAS_W, CANVAS_H, seed)
    sea_overlay = np.full_like(bg, (212, 198, 168))
    bg = cv2.addWeighted(bg, 0.65, sea_overlay, 0.35, 0)
    for gx in range(0, CANVAS_W, 200):
        cv2.line(bg, (gx, 0), (gx, CANVAS_H), (185, 178, 160), 1)
    for gy in range(0, CANVAS_H, 200):
        cv2.line(bg, (0, gy), (CANVAS_W, gy), (185, 178, 160), 1)

    if region in ("italy", "italy_coast", "rome_forum", "training_field"):
        italy = np.array([[650, 120], [920, 160], [1080, 380], [1260, 620], [1500, 880], [1620, 1080], [1420, 1180], [1260, 960], [1040, 720], [820, 520], [640, 340]], np.int32)
        _draw_relief_landmass(bg, italy, (110, 118, 196), seed)
    else:
        med_north = np.array([[120, 80], [2220, 100], [2180, 620], [1640, 580], [1240, 760], [840, 540], [280, 640]], np.int32)
        med_south = np.array([[160, 940], [2200, 960], [2240, 1340], [160, 1340]], np.int32)
        _draw_relief_landmass(bg, med_north, (110, 118, 196), seed)
        _draw_relief_landmass(bg, med_south, (158, 178, 194), seed + 3)

    return bg


def load_or_draw_sprite(sp: Dict) -> np.ndarray:
    """
    Priority 1: Load custom AI-generated transparent PNG from assets/sprites/<id>.png
    Priority 2: Load custom sprite from assets/sprites/<role>_<prop>.png or <role>.png
    Priority 3: Fallback to procedural Chibi Peg-Doll RGBA sprite
    """
    candidates = [
        os.path.join("assets", "sprites", f"{sp.get('id', '')}.png"),
        os.path.join("assets", "sprites", f"{sp.get('role', '')}_{sp.get('prop', '')}.png"),
        os.path.join("assets", "sprites", f"{sp.get('role', '')}.png"),
    ]
    for path in candidates:
        if os.path.exists(path):
            pil = Image.open(path).convert("RGBA")
            # Normalize height to ~320px while preserving aspect ratio
            target_h = int(sp.get("height", 320))
            ratio = target_h / max(1, pil.height)
            pil = pil.resize((max(2, int(pil.width * ratio)), target_h), Image.Resampling.LANCZOS)
            return np.array(pil)

    return draw_chibi_peg_rgba(sp.get("role", "roman"), sp.get("prop", ""))


def draw_chibi_peg_rgba(role: str, prop: str) -> np.ndarray:
    """Fallback procedural Chibi Peg-Doll RGBA sprite."""
    w, h = 280, 320
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = w // 2

    if role.startswith("ship_"):
        hull_col = (140, 62, 50, 255) if role == "ship_roman" else (110, 65, 130, 255)
        d.polygon([(40, 190), (240, 190), (210, 245), (70, 245)], fill=hull_col, outline=(40, 30, 20, 255))
        d.rectangle([134, 85, 146, 190], fill=(95, 65, 40, 255), outline=(40, 30, 20, 255))
        sail_col = (240, 232, 210, 255) if role == "ship_roman" else (215, 190, 230, 255)
        d.polygon([(146, 92), (225, 132), (146, 172)], fill=sail_col, outline=(50, 40, 30, 255))
        return np.array(img)

    if role == "year_card":
        d.rounded_rectangle([30, 110, 250, 210], radius=14, fill=(242, 228, 196, 255), outline=(85, 60, 35, 255), width=4)
        d.text((68, 142), str(prop), fill=(140, 32, 32, 255), font=FONT_CAPTION)
        return np.array(img)

    body_col = (180, 42, 42, 255) if role == "roman" else ((65, 115, 165, 255) if role == "enemy" else (115, 95, 75, 255))
    d.ellipse([cx - 52, 268, cx + 52, 294], fill=(0, 0, 0, 75))
    d.polygon([(cx - 34, 155), (cx + 34, 155), (cx + 52, 275), (cx - 52, 275)], fill=body_col, outline=(30, 25, 20, 255))
    d.ellipse([cx - 38, 76, cx + 38, 152], fill=(248, 218, 188, 255), outline=(30, 25, 20, 255), width=3)
    d.ellipse([cx - 17, 106, cx - 9, 114], fill=(20, 20, 20, 255))
    d.ellipse([cx + 9, 106, cx + 17, 114], fill=(20, 20, 20, 255))
    d.line([(cx - 10, 128), (cx + 10, 128)], fill=(30, 25, 20, 255), width=3)
    if role == "roman":
        d.chord([cx - 42, 62, cx + 42, 112], start=180, end=360, fill=(165, 170, 178, 255), outline=(30, 25, 20, 255), width=3)
        d.rectangle([cx - 12, 44, cx + 12, 66], fill=(205, 40, 40, 255), outline=(30, 25, 20, 255), width=2)
    d.line([(cx - 34, 180), (cx - 68, 205)], fill=(20, 20, 20, 255), width=4)
    d.ellipse([cx - 78, 196, cx - 58, 216], fill=(252, 252, 252, 255), outline=(20, 20, 20, 255), width=2)
    d.line([(cx + 34, 180), (cx + 68, 195)], fill=(20, 20, 20, 255), width=4)
    d.ellipse([cx + 58, 186, cx + 78, 206], fill=(252, 252, 252, 255), outline=(20, 20, 20, 255), width=2)
    return np.array(img)


def composite_rgba(bg_bgr: np.ndarray, sprite_rgba: np.ndarray, cx: int, cy: int, scale: float) -> None:
    if scale <= 0.02:
        return
    sh, sw = sprite_rgba.shape[:2]
    nw, nh = max(2, int(sw * scale)), max(2, int(sh * scale))
    resized = cv2.resize(sprite_rgba, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

    x1, y1 = cx - nw // 2, cy - nh // 2
    x2, y2 = x1 + nw, y1 + nh
    bh, bw = bg_bgr.shape[:2]
    ox1, oy1 = max(0, x1), max(0, y1)
    ox2, oy2 = min(bw, x2), min(bh, y2)
    if ox1 >= ox2 or oy1 >= oy2:
        return

    sx1, sy1 = ox1 - x1, oy1 - y1
    sx2, sy2 = sx1 + (ox2 - ox1), sy1 + (oy2 - oy1)
    patch = resized[sy1:sy2, sx1:sx2]
    alpha = (patch[:, :, 3:4].astype(np.float32)) / 255.0
    rgb = patch[:, :, :3][:, :, ::-1].astype(np.float32)
    dst = bg_bgr[oy1:oy2, ox1:ox2].astype(np.float32)
    bg_bgr[oy1:oy2, ox1:ox2] = np.clip(dst * (1.0 - alpha) + rgb * alpha, 0, 255).astype(np.uint8)


def apply_camera_25d(canvas: np.ndarray, zoom: float, pan_x: float, pan_y: float, tilt: float, shake_offset: Tuple[float, float]) -> np.ndarray:
    ch, cw = canvas.shape[:2]
    cx = cw / 2.0 + pan_x + shake_offset[0]
    cy = ch / 2.0 + pan_y + shake_offset[1]
    half_w = (WIDTH / 2.0) / max(0.5, zoom)
    half_h = (HEIGHT / 2.0) / max(0.5, zoom)

    src_pts = np.float32([
        [cx - half_w, cy - half_h],
        [cx + half_w, cy - half_h],
        [cx + half_w, cy + half_h],
        [cx - half_w, cy + half_h],
    ])
    inset = tilt * 4.5
    dst_pts = np.float32([[inset, 0], [WIDTH - inset, 0], [WIDTH, HEIGHT], [0, HEIGHT]])
    mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return cv2.warpPerspective(canvas, mat, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def apply_vhs_rewind(frame: np.ndarray, t_sec: float) -> np.ndarray:
    out = frame.copy()
    out[::4, :] = (out[::4, :].astype(np.float32) * 0.55).astype(np.uint8)
    shift = int(12 * math.sin(t_sec * 47.0))
    out = np.roll(out, shift, axis=1)
    pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    d.rounded_rectangle([60, 50, 420, 130], radius=12, fill=(20, 20, 25, 220))
    d.text((84, 62), "<<< REWIND", fill=(255, 255, 255), font=FONT_VHS)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def draw_overlays(frame: np.ndarray, scene: Dict, t_sec: float, sprite_positions: Dict[str, Tuple[int, int]]) -> np.ndarray:
    pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil, "RGBA")

    # Overhead 2-4 word callout bubble with real spring-pop scaling & speech tail
    callout = scene.get("overhead_callout")
    if callout and t_sec >= callout.get("pop_sec", 9999):
        elapsed = t_sec - callout["pop_sec"]
        sc = spring_pop_scale(elapsed, 0.28)
        if sc > 0.15:
            target = callout.get("target")
            tx, ty = sprite_positions.get(target, (WIDTH // 2, HEIGHT // 2))
            bx = max(180, min(WIDTH - 180, tx))
            by = max(100, ty - 165)
            text = callout["text"]
            bw = int(max(150, len(text) * 16 + 48) * sc)
            bh = int(56 * sc)
            # Soft shadow
            d.rounded_rectangle([bx - bw // 2 + 4, by - bh // 2 + 5, bx + bw // 2 + 4, by + bh // 2 + 5], radius=16, fill=(0, 0, 0, 70))
            # Bubble + pointer tail
            d.polygon([(bx - 12, by + bh // 2 - 2), (bx + 12, by + bh // 2 - 2), (bx, by + bh // 2 + int(16 * sc))], fill=(255, 252, 240, 248))
            d.rounded_rectangle([bx - bw // 2, by - bh // 2, bx + bw // 2, by + bh // 2], radius=16, fill=(255, 252, 240, 248), outline=(35, 30, 25, 255), width=3)
            if sc > 0.65:
                d.text((bx - bw // 2 + 24, by - 16), text, fill=(25, 25, 25, 255), font=FONT_CALLOUT)

    # Crisp Lower-Third Caption (2-4 words max)
    caption = scene.get("caption", "")
    if caption:
        cw = max(260, len(caption) * 22 + 64)
        cx, cy = WIDTH // 2, HEIGHT - 74
        d.rounded_rectangle([cx - cw // 2 + 3, cy - 28, cx + cw // 2 + 3, cy + 34], radius=10, fill=(0, 0, 0, 90))
        d.rounded_rectangle([cx - cw // 2, cy - 31, cx + cw // 2, cy + 31], radius=10, fill=(18, 18, 22, 220), outline=(215, 180, 95, 240), width=2)
        d.text((cx - cw // 2 + 32, cy - 20), caption, fill=(250, 246, 235, 255), font=FONT_CAPTION)

    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def validate_config(config: Dict) -> List[str]:
    errors = []
    if config.get("resolution") != [WIDTH, HEIGHT]:
        errors.append(f"Expected resolution [1920, 1080], got {config.get('resolution')}")
    if config.get("fps") != 30:
        errors.append(f"Expected fps 30, got {config.get('fps')}")
    scenes = config.get("scenes", [])
    if not scenes:
        errors.append("No scenes found in config.")
    prev_end = 0.0
    for s in scenes:
        if s["start_sec"] < prev_end - 1e-6:
            errors.append(f"Scene {s['scene_id']} overlaps previous scene.")
        if s["end_sec"] <= s["start_sec"]:
            errors.append(f"Scene {s['scene_id']} has non-positive duration.")
        prev_end = s["end_sec"]
    return errors


def render_video(config: Dict, output_path: str, require_keyframes: bool = False) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fps = int(config["fps"])
    total_frames = int(config.get("total_frames") or round(config["scenes"][-1]["end_sec"] * fps))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (WIDTH, HEIGHT))

    sprite_cache: Dict[str, np.ndarray] = {}
    scenes = config["scenes"]

    for s_idx, scene in enumerate(scenes):
        bg_base = generate_scene_background(scene, require_keyframes=require_keyframes)
        sf, ef = int(scene["start_frame"]), int(scene["end_frame"])
        if s_idx == len(scenes) - 1:
            ef = max(ef, total_frames)
        cam = scene["camera"]
        dur = max(0.01, scene["end_sec"] - scene["start_sec"])

        for f_idx in range(sf, ef):
            t_sec = f_idx / fps
            u = smoothstep((t_sec - scene["start_sec"]) / dur)
            zoom = cam["zoom_start"] + (cam["zoom_end"] - cam["zoom_start"]) * u
            pan_x = cam["pan_x"][0] + (cam["pan_x"][1] - cam["pan_x"][0]) * u
            pan_y = cam["pan_y"][0] + (cam["pan_y"][1] - cam["pan_y"][0]) * u
            tilt = float(cam.get("tilt", 1.5))

            canvas = bg_base.copy()
            sprite_screen_pos: Dict[str, Tuple[int, int]] = {}

            for sp in scene.get("sprites", []):
                cache_key = f"{sp.get('id')}_{sp.get('role')}_{sp.get('prop')}"
                if cache_key not in sprite_cache:
                    sprite_cache[cache_key] = load_or_draw_sprite(sp)
                rgba = sprite_cache[cache_key]

                px = int(sp["pos"][0] * CANVAS_W)
                py = int(sp["pos"][1] * CANVAS_H)
                trig = float(sp.get("trigger_sec", scene["start_sec"]))
                anim = sp.get("anim", "spring_bounce_pop")
                elapsed = t_sec - trig

                scale = 1.0
                if anim == "spring_bounce_pop":
                    scale = spring_pop_scale(elapsed)
                elif anim == "stamp_in":
                    scale = 1.0 if elapsed >= 0.18 else (1.35 - 0.35 * smoothstep(max(0.0, elapsed) / 0.18)) if elapsed >= 0 else 0.0
                elif anim == "sail_with_wake":
                    scale = spring_pop_scale(elapsed)
                    if elapsed > 0:
                        px += int(min(180, elapsed * 45))
                        cv2.ellipse(canvas, (px - 60, py + 45), (70, 16), 0, 140, 220, (245, 250, 255), 3, cv2.LINE_AA)
                elif anim == "attacker_lunge":
                    scale = spring_pop_scale(elapsed)
                    if 0 <= elapsed < 0.35:
                        px += int(55 * math.sin((elapsed / 0.35) * math.pi))
                elif anim == "recoil_shudder":
                    scale = spring_pop_scale(elapsed)
                    if 0 <= elapsed < 0.45:
                        px += int(14 * math.sin(elapsed * 55.0) * (1.0 - elapsed / 0.45))
                elif anim == "draw_dashed_path":
                    scale = spring_pop_scale(elapsed)
                    if elapsed > 0:
                        steps = min(10, int(elapsed * 5) + 1)
                        for k in range(steps):
                            cv2.circle(canvas, (px - 180 + k * 36, py + 30 - k * 4), 6, (185, 45, 45), -1)

                composite_rgba(canvas, rgba, px, py, scale)
                # Accurate screen-space projection accounting for pan_x, pan_y, and zoom
                sx = int((px - (CANVAS_W / 2.0 + pan_x)) * zoom + WIDTH / 2.0)
                sy = int((py - (CANVAS_H / 2.0 + pan_y)) * zoom + HEIGHT / 2.0)
                sprite_screen_pos[sp["id"]] = (sx, sy)

            shake = (0.0, 0.0)
            if cam.get("shake_sec") is not None:
                se = t_sec - float(cam["shake_sec"])
                if 0.0 <= se < 0.4:
                    amp = 14.0 * (1.0 - se / 0.4)
                    shake = (amp * math.sin(se * 70.0), amp * math.cos(se * 55.0))

            frame = apply_camera_25d(canvas, zoom, pan_x, pan_y, tilt, shake)

            if cam.get("whip_pan_cut") and (f_idx - sf) < 4:
                k = np.zeros((1, 19), dtype=np.float32)
                k[0, :] = 1.0 / 19.0
                frame = cv2.filter2D(frame, -1, k)

            trans = scene.get("transition")
            if trans and trans.get("type") == "vhs_rewind":
                if trans["start_sec"] <= t_sec <= trans["end_sec"]:
                    frame = apply_vhs_rewind(frame, t_sec)

            frame = draw_overlays(frame, scene, t_sec, sprite_screen_pos)
            writer.write(frame)

    writer.release()
    print(f"Rendered {total_frames} frames to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="16:9 2.5D Historical Map Animation Engine")
    parser.add_argument("--config", required=True, help="Path to scene_config.json")
    parser.add_argument("--output", default="build/video_raw.mp4", help="Output MP4 path")
    parser.add_argument("--validate-only", action="store_true", help="Validate config without full render")
    parser.add_argument("--require-keyframes", action="store_true", help="Fail if AI keyframes are missing instead of drawing fallback polygons")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    errors = validate_config(config)
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    if args.validate_only:
        bg = generate_scene_background(config["scenes"][0], require_keyframes=args.require_keyframes)
        sp = draw_chibi_peg_rgba("roman", "shield")
        composite_rgba(bg, sp, CANVAS_W // 2, CANVAS_H // 2, 1.0)
        frame = apply_camera_25d(bg, 1.05, 10.0, -5.0, 2.0, (0.0, 0.0))
        assert frame.shape == (HEIGHT, WIDTH, 3)
        print(f"Validation OK: {len(config['scenes'])} scenes, {config.get('total_frames')} frames, 1920x1080 @ 30 FPS.")
        return

    render_video(config, args.output, require_keyframes=args.require_keyframes)


if __name__ == "__main__":
    main()
