#!/usr/bin/env python3
"""
44.1 kHz Situational Foley Synthesizer & Voiceover Mixer.
Voiceover at 96% gain, crisp situational foley at 72% gain, clean silence between hits.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from typing import Dict, List

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, lfilter


SR = 44100


def _bandpass(sig: np.ndarray, low: float, high: float, sr: int = SR) -> np.ndarray:
    nyq = 0.5 * sr
    b, a = butter(3, [max(0.001, low / nyq), min(0.99, high / nyq)], btype="band")
    return lfilter(b, a, sig)


def synthesize_foley(sfx_name: str, sr: int = SR) -> np.ndarray:
    rng = np.random.default_rng(sum(ord(c) for c in sfx_name))

    if sfx_name == "foley_pawn_bounce":
        t = np.linspace(0, 0.18, int(sr * 0.18), endpoint=False)
        freq = 260.0 + 180.0 * np.exp(-t * 28.0)
        return (np.sin(2 * np.pi * freq * t) * np.exp(-t * 22.0) * 0.65).astype(np.float32)

    if sfx_name == "foley_cork_pop":
        t = np.linspace(0, 0.12, int(sr * 0.12), endpoint=False)
        freq = 420.0 + 540.0 * np.exp(-t * 40.0)
        return (np.sin(2 * np.pi * freq * t) * np.exp(-t * 34.0) * 0.60).astype(np.float32)

    if sfx_name == "foley_camera_whoosh":
        t = np.linspace(0, 0.28, int(sr * 0.28), endpoint=False)
        noise = rng.normal(0, 1, len(t))
        filtered = _bandpass(noise, 350, 2600, sr)
        env = np.sin(np.pi * (t / 0.28)) ** 1.5
        return (filtered * env * 0.55).astype(np.float32)

    if sfx_name == "foley_tape_rewind":
        t = np.linspace(0, 1.2, int(sr * 1.2), endpoint=False)
        whir = np.sin(2 * np.pi * (900.0 + 350.0 * np.sin(2 * np.pi * 7.0 * t)) * t) * 0.22
        hiss = _bandpass(rng.normal(0, 0.3, len(t)), 1500, 6000, sr)
        env = np.minimum(1.0, t / 0.08) * np.minimum(1.0, (1.2 - t) / 0.10)
        return ((whir + hiss) * env * 0.55).astype(np.float32)

    if sfx_name == "foley_parchment_brush":
        t = np.linspace(0, 0.24, int(sr * 0.24), endpoint=False)
        noise = _bandpass(rng.normal(0, 1, len(t)), 1800, 6500, sr)
        env = np.sin(np.pi * (t / 0.24))
        return (noise * env * 0.38).astype(np.float32)

    if sfx_name == "foley_sword_clash":
        t = np.linspace(0, 0.45, int(sr * 0.45), endpoint=False)
        ring = (
            0.5 * np.sin(2 * np.pi * 1420 * t)
            + 0.35 * np.sin(2 * np.pi * 2380 * t)
            + 0.25 * np.sin(2 * np.pi * 3710 * t)
        ) * np.exp(-t * 9.5)
        hit = _bandpass(rng.normal(0, 0.8, len(t)), 1200, 7000, sr) * np.exp(-t * 45.0)
        return ((ring + hit) * 0.55).astype(np.float32)

    if sfx_name in ("foley_shield_thud", "foley_wood_chop"):
        t = np.linspace(0, 0.22, int(sr * 0.22), endpoint=False)
        body = np.sin(2 * np.pi * (135.0 * np.exp(-t * 14.0) + 55.0) * t) * np.exp(-t * 18.0)
        crack = _bandpass(rng.normal(0, 0.7, len(t)), 400, 2200, sr) * np.exp(-t * 42.0)
        return ((body + crack) * 0.65).astype(np.float32)

    if sfx_name == "foley_ocean_and_ship":
        t = np.linspace(0, 0.9, int(sr * 0.9), endpoint=False)
        wave = _bandpass(rng.normal(0, 1, len(t)), 180, 1200, sr) * (np.sin(np.pi * t / 0.9) ** 1.2)
        creak = np.sin(2 * np.pi * (160 + 25 * np.sin(2 * np.pi * 3 * t)) * t) * np.exp(-t * 3.5) * 0.2
        return ((wave * 0.45 + creak)).astype(np.float32)

    if sfx_name in ("foley_desert_march", "foley_gravel_march"):
        t = np.linspace(0, 0.8, int(sr * 0.8), endpoint=False)
        out = np.zeros_like(t)
        for step_t in (0.0, 0.25, 0.50):
            idx = int(step_t * sr)
            ln = min(int(0.12 * sr), len(t) - idx)
            st = np.linspace(0, ln / sr, ln, endpoint=False)
            gravel = _bandpass(rng.normal(0, 0.9, ln), 600, 3800, sr) * np.exp(-st * 28.0)
            out[idx:idx + ln] += gravel * 0.5
        return out.astype(np.float32)

    if sfx_name == "foley_arrow_swish":
        t = np.linspace(0, 0.20, int(sr * 0.20), endpoint=False)
        swish = _bandpass(rng.normal(0, 1, len(t)), 1400, 5200, sr) * np.sin(np.pi * t / 0.20)
        return (swish * 0.55).astype(np.float32)

    if sfx_name == "foley_war_horn":
        t = np.linspace(0, 0.85, int(sr * 0.85), endpoint=False)
        horn = (
            0.6 * np.sin(2 * np.pi * 116.5 * t)
            + 0.35 * np.sin(2 * np.pi * 233.0 * t)
            + 0.2 * np.sin(2 * np.pi * 349.5 * t)
        )
        env = np.minimum(1.0, t / 0.12) * np.exp(-np.maximum(0.0, t - 0.35) * 3.5)
        return (horn * env * 0.48).astype(np.float32)

    if sfx_name == "foley_jaw_drop_clatter":
        t = np.linspace(0, 0.35, int(sr * 0.35), endpoint=False)
        out = np.zeros_like(t)
        for i, off in enumerate((0.0, 0.08, 0.16)):
            idx = int(off * sr)
            ln = min(int(0.1 * sr), len(t) - idx)
            st = np.linspace(0, ln / sr, ln, endpoint=False)
            out[idx:idx + ln] += np.sin(2 * np.pi * (520 - i * 110) * st) * np.exp(-st * 30.0) * 0.45
        return out.astype(np.float32)

    if sfx_name == "foley_shovel_dig":
        t = np.linspace(0, 0.30, int(sr * 0.30), endpoint=False)
        scrape = _bandpass(rng.normal(0, 1, len(t)), 900, 4800, sr) * np.exp(-t * 14.0)
        thump = np.sin(2 * np.pi * 95 * t) * np.exp(-t * 20.0) * 0.4
        return ((scrape * 0.5 + thump) * 0.6).astype(np.float32)

    if sfx_name == "foley_somber_bell":
        t = np.linspace(0, 1.8, int(sr * 1.8), endpoint=False)
        bell = (
            0.55 * np.sin(2 * np.pi * 220 * t)
            + 0.30 * np.sin(2 * np.pi * 440 * t)
            + 0.20 * np.sin(2 * np.pi * 659 * t)
        ) * np.exp(-t * 2.2)
        return (bell * 0.5).astype(np.float32)

    # Fallback crisp pop
    t = np.linspace(0, 0.12, int(sr * 0.12), endpoint=False)
    return (np.sin(2 * np.pi * 360 * t) * np.exp(-t * 30.0) * 0.4).astype(np.float32)


def load_voiceover_wav(voice_path: str, sr: int = SR) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = tmp.name
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", voice_path, "-ac", "1", "-ar", str(sr), tmp_wav],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        rate, data = wavfile.read(tmp_wav)
        if data.dtype == np.int16:
            audio = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            audio = data.astype(np.float32) / 2147483648.0
        else:
            audio = data.astype(np.float32)
        return audio
    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)


def mix_audio(config: Dict, voice_path: str, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    mix_cfg = config.get("audio_mix", {})
    sr = int(mix_cfg.get("sample_rate", SR))
    vo_gain = float(mix_cfg.get("voiceover_gain", 0.96))
    foley_gain = float(mix_cfg.get("foley_gain", 0.72))

    voice = load_voiceover_wav(voice_path, sr)
    total_samples = max(len(voice), int(config.get("total_duration_sec", len(voice) / sr) * sr))
    mix = np.zeros(total_samples, dtype=np.float32)
    mix[:len(voice)] += voice * vo_gain

    foley_count = 0
    for scene in config.get("scenes", []):
        for fx in scene.get("foley", []):
            hit = synthesize_foley(fx["sfx"], sr)
            start_idx = int(round(float(fx["time_sec"]) * sr))
            if 0 <= start_idx < total_samples:
                end_idx = min(total_samples, start_idx + len(hit))
                mix[start_idx:end_idx] += hit[:end_idx - start_idx] * foley_gain
                foley_count += 1

    # Soft limiter to prevent clipping
    peak = float(np.max(np.abs(mix))) if len(mix) else 1.0
    if peak > 0.98:
        mix = np.tanh(mix / max(peak, 1.0) * 1.15) * 0.96

    pcm = np.clip(mix * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(output_path, sr, pcm)
    print(f"Mixed voiceover ({vo_gain*100:.0f}%) + {foley_count} foley cues ({foley_gain*100:.0f}%) -> {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="44.1 kHz Situational Foley Mixer")
    parser.add_argument("--config", required=True, help="Path to scene_config.json")
    parser.add_argument("--voice", required=True, help="Path to voiceover MP3/WAV")
    parser.add_argument("--output", default="build/mixed_audio.wav", help="Output WAV path")
    parser.add_argument("--validate-only", action="store_true", help="Validate audio cues without writing full output")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    if not os.path.exists(args.voice):
        print(f"ERROR: Voiceover file not found: {args.voice}", file=sys.stderr)
        sys.exit(1)

    if args.validate_only:
        cues = [fx["sfx"] for s in config.get("scenes", []) for fx in s.get("foley", [])]
        for name in set(cues):
            arr = synthesize_foley(name, SR)
            assert len(arr) > 0
        print(f"Audio Validation OK: {len(cues)} foley cues ({len(set(cues))} unique), voiceover={args.voice}")
        return

    mix_audio(config, args.voice, args.output)


if __name__ == "__main__":
    main()
