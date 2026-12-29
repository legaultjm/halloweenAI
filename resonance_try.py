#!/usr/bin/env python3
"""Play one Pete line three ways, so the enclosure resonance can be compared."""

import json
import subprocess
import urllib.request
import wave
from pathlib import Path

import numpy as np

from porch_sight import setting

URL = f"http://{setting('PORCH_PC', 'localhost')}:8001/speak"
LINE = "Listen closely. I am Pete the Pumpkin, and this porch is mine."
DEVICE = "plughw:0,0"
OUT = Path("/tmp/resonance")


def biquad(samples, b, a):
    b = np.asarray(b, dtype=np.float64) / a[0]
    a = np.asarray(a, dtype=np.float64) / a[0]
    x = np.asarray(samples, dtype=np.float64)
    y = np.zeros_like(x)
    x1 = x2 = y1 = y2 = 0.0
    for i, value in enumerate(x):
        current = b[0] * value + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2
        y[i] = current
        x2, x1 = x1, value
        y2, y1 = y1, current
    return y


def highpass(samples, rate, freq, q=0.707):
    w = 2 * np.pi * freq / rate
    cw = np.cos(w)
    alpha = np.sin(w) / (2 * q)
    return biquad(
        samples,
        [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2],
        [1 + alpha, -2 * cw, 1 - alpha],
    )


def lowshelf(samples, rate, freq, db, q=0.707):
    a = 10 ** (db / 40)
    w = 2 * np.pi * freq / rate
    cw, sw = np.cos(w), np.sin(w)
    alpha = sw / (2 * q)
    two = 2 * np.sqrt(a) * alpha
    return biquad(
        samples,
        [
            a * ((a + 1) - (a - 1) * cw + two),
            2 * a * ((a - 1) - (a + 1) * cw),
            a * ((a + 1) - (a - 1) * cw - two),
        ],
        [
            (a + 1) + (a - 1) * cw + two,
            -2 * ((a - 1) + (a + 1) * cw),
            (a + 1) + (a - 1) * cw - two,
        ],
    )


def peak(samples, rate, freq, db, q=1.0):
    a = 10 ** (db / 40)
    w = 2 * np.pi * freq / rate
    cw, sw = np.cos(w), np.sin(w)
    alpha = sw / (2 * q)
    return biquad(
        samples,
        [1 + alpha * a, -2 * cw, 1 - alpha * a],
        [1 + alpha / a, -2 * cw, 1 - alpha / a],
    )


def normalize(samples):
    top = float(np.max(np.abs(samples))) + 1e-9
    return samples / top * 0.9


def write(path, samples, rate):
    audio = np.clip(samples, -1, 1)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes((audio * 32767).astype(np.int16).tobytes())


def beep(count, rate):
    tone = np.sin(2 * np.pi * 880 * np.arange(int(0.12 * rate)) / rate) * 0.25
    gap = np.zeros(int(0.12 * rate))
    parts = []
    for _ in range(count):
        parts.extend([tone, gap])
    parts.append(np.zeros(int(0.45 * rate)))
    return np.concatenate(parts)


def fetch():
    req = urllib.request.Request(
        URL,
        data=json.dumps({"text": LINE}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        raw = response.read()
    path = OUT / "original.wav"
    path.write_bytes(raw)
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        samples = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)
    return samples.astype(np.float64) / 32768.0, rate


def play(path):
    subprocess.run(["aplay", "-q", "-D", DEVICE, str(path)], check=True)


def main():
    OUT.mkdir(exist_ok=True)
    voice, rate = fetch()
    versions = {
        "one": highpass(voice, rate, 180),
        "two": peak(highpass(voice, rate, 90), rate, 320, -7, q=1.1),
        "three": lowshelf(voice, rate, 700, -8),
    }
    for name, samples in versions.items():
        write(OUT / f"{name}.wav", normalize(samples), rate)
    silence = np.zeros(int(0.7 * rate))
    for count, name in enumerate(("one", "two", "three"), start=1):
        with wave.open(str(OUT / f"{name}.wav"), "rb") as handle:
            clip = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)
        clip = clip.astype(np.float64) / 32768.0
        write(OUT / f"play-{name}.wav", np.concatenate([beep(count, rate), clip, silence]), rate)
        print(f"PLAY {count} {name}", flush=True)
        play(OUT / f"play-{name}.wav")


if __name__ == "__main__":
    main()
