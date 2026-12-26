#!/usr/bin/env python3
"""Downloads authentic Star Wars SFX & orchestral music from MichaelEGA/Open-Galaxy,
normalizes SFX to 44.1 kHz mono 16-bit PCM packed into assets/sfx.eawa (loaded directly in pure Blood),
and transcodes looping orchestral music tracks to compact AAC (.m4a) in assets/audio/ for macOS AVAudioPlayer.
"""
import math
import os
import shutil
import struct
import subprocess
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(ROOT, "assets")
AUDIO_DIR = os.path.join(ASSETS_DIR, "audio")
TMP_DIR = "/tmp/eaw_blood_audio"
OG = "https://raw.githubusercontent.com/MichaelEGA/Open-Galaxy/main/Assets/Resources/audio/"

# Exact order matches SoundEvent enum in sim.blood (0..11)!
# (id, name, relative_url, max_seconds, gain_scale)
SFX_CLIPS = [
    (0,  "empire_laser",    "audioclips/weapon01_tiefighterlaser.wav",   0.85, 0.72),
    (1,  "rebel_laser",     "audioclips/weapon02_xwinglaser.wav",        0.85, 0.72),
    (2,  "turbolaser",      "audioclips/Turbolaser.wav",                 1.20, 0.88),
    (3,  "ion_bolt",        "audioclips/weapon_ioncannon.wav",           1.00, 0.78),
    (4,  "torpedo",         "audioclips/weapon03_protontorpedo.wav",     1.20, 0.85),
    (5,  "explosion_small", "audioclips/mid_explosion_01.wav",           1.80, 0.90),
    (6,  "explosion_big",   "audioclips/proton_explosion1.wav",          2.80, 1.00),
    (7,  "shield_hit",      "audioclips/impact01_laserhitshield.wav",    0.75, 0.70),
    (8,  "hyperspace",      "audioclips/hyperspace03_exit.wav",          2.20, 0.95),
    (9,  "tie_screech",     "audioclips/engine01_tiefighter.wav",        1.60, 0.76),
    (10, "ui_click",        "audioclips/beep01_toggle.wav",              0.45, 0.65),
    (11, "station_upgrade", "audioclips/beep06_positive.wav",            0.90, 0.80),
    (12, "alert_warning",   "audioclips/beep_warning.mp3",               0.85, 0.72),
    (13, "target_lock",     "audioclips/beep_targetlock.wav",            0.60, 0.68),
    (14, "ability_surge",   "audioclips/weapon_plasma.wav",              1.15, 0.85),
    (15, "droid_chirp",     "audioclips/r2d2.wav",                       1.10, 0.75),
]

# Looping orchestral Star Wars themes (0=menu, 1=battle_civilwar, 2=battle_clonewars, 3=galactic)
MUSIC_TRACKS = [
    ("music_menu.m4a",      "musicclips/march01.mp3"),
    ("music_battle.m4a",    "musicclips/battle.mp3"),
    ("music_clonewars.m4a", "musicclips/republic.mp3"),
    ("music_galactic.m4a",  "musicclips/theforce.mp3"),
]


def quote_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, urllib.parse.quote(parts.path), parts.query, parts.fragment))


def download(url: str, dst: str):
    if os.path.exists(dst) and os.path.getsize(dst) > 128:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    req = urllib.request.Request(quote_url(url), headers={"User-Agent": "eaw-blood-audio-builder"})
    with urllib.request.urlopen(req, timeout=45) as resp, open(dst, "wb") as f:
        shutil.copyfileobj(resp, f)


def decode_to_mono_i16_44k(src: str, max_secs: float, gain_scale: float):
    """Uses macOS built-in afconvert to decode any wav/mp3/ogg into 44100 Hz mono LEI16 PCM,
    peak-normalizes cleanly, applies short fade-out at truncation boundary, and returns int16 list.
    """
    raw_wav = src + ".44k.wav"
    subprocess.run(
        ["afconvert", "-f", "WAVE", "-d", "LEI16@44100", "-c", "1", src, raw_wav],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    data = open(raw_wav, "rb").read()
    # Find 'data' chunk in WAV header
    pos = 12
    pcm = b""
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        csz = struct.unpack_from("<I", data, pos + 4)[0]
        if cid == b"data":
            pcm = data[pos + 8:pos + 8 + csz]
            break
        pos += 8 + csz + (csz & 1)
    if not pcm:
        raise RuntimeError(f"No PCM data chunk in {raw_wav}")

    n = len(pcm) // 2
    samples = list(struct.unpack(f"<{n}h", pcm[:n * 2]))
    max_n = int(44100 * max_secs)
    if len(samples) > max_n:
        samples = samples[:max_n]

    # Trim leading/trailing pure silence so lasers fire with zero lag!
    lo = 0
    while lo < len(samples) and abs(samples[lo]) < 90:
        lo += 1
    hi = len(samples)
    while hi > lo + 200 and abs(samples[hi - 1]) < 60:
        hi -= 1
    samples = samples[max(0, lo - 32):min(len(samples), hi + 256)]

    # Peak normalize to 0.90 * gain_scale
    peak = max((abs(s) for s in samples), default=1)
    scale = (29500.0 * gain_scale) / max(1, peak)
    out = [max(-32767, min(32767, int(s * scale))) for s in samples]

    # Smooth 4ms fade-in & 25ms fade-out to eliminate any click/pop
    fi = min(160, len(out) // 8)
    for i in range(fi):
        out[i] = int(out[i] * (i / max(1, fi)))
    fo = min(1100, len(out) // 4)
    for i in range(fo):
        idx = len(out) - 1 - i
        out[idx] = int(out[idx] * (i / max(1, fo)))
    return out


def main():
    os.makedirs(AUDIO_DIR, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)

    all_samples = []
    ranges = []
    for cid, name, rel_url, max_s, gain in SFX_CLIPS:
        ext = os.path.splitext(rel_url)[1]
        raw = os.path.join(TMP_DIR, f"{cid:02d}_{name}{ext}")
        print(f"[SFX {cid:02d}] Downloading {name} ({rel_url})...")
        download(OG + rel_url, raw)
        pcm = decode_to_mono_i16_44k(raw, max_s, gain)
        first = len(all_samples)
        all_samples.extend(pcm)
        ranges.append((first, len(pcm)))
        print(f"         -> {len(pcm)} samples ({len(pcm)/44100.0:.2f}s)")

    # Write binary pack: magic "EAWA" (0x41574145), version 1, clip_count, sample_count,
    # [first_sample: u32, sample_count: u32] * clip_count, followed by i16 PCM samples
    sfx_path = os.path.join(ASSETS_DIR, "sfx.eawa")
    with open(sfx_path, "wb") as f:
        f.write(struct.pack("<4I", 0x41574145, 1, len(ranges), len(all_samples)))
        for first, cnt in ranges:
            f.write(struct.pack("<2I", first, cnt))
        f.write(struct.pack(f"<{len(all_samples)}h", *all_samples))
    print(f"Wrote {sfx_path} ({os.path.getsize(sfx_path) / (1024 * 1024):.2f} MB)")

    # Transcode orchestral Star Wars music tracks to compact 96 kbps AAC (.m4a)
    for out_name, rel_url in MUSIC_TRACKS:
        ext = os.path.splitext(rel_url)[1]
        raw = os.path.join(TMP_DIR, out_name + ext)
        dst = os.path.join(AUDIO_DIR, out_name)
        print(f"[MUSIC] Downloading {out_name} ({rel_url})...")
        download(OG + rel_url, raw)
        subprocess.run(
            ["afconvert", "-f", "m4af", "-d", "aac", "-b", "96000", raw, dst],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        print(f"        -> {dst} ({os.path.getsize(dst) / (1024 * 1024):.2f} MB)")

    shutil.rmtree(TMP_DIR, ignore_errors=True)
    print("Audio build complete!")


if __name__ == "__main__":
    main()
