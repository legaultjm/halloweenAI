#!/usr/bin/env python3
"""Measure whether WebRTC AEC3 can separate the USB speakers from the CMTECK mic."""

import json
import sys
import time

import numpy as np

from porch_audio import (
    RESULT_PATH,
    SR,
    Duplex,
    best_erle,
    ensure_mic_boost,
    load_result,
    rms,
    save_result,
    write_wav,
)


def stimulus(seconds=4.0):
    t = np.arange(int(seconds * SR)) / SR
    tone = np.sin(2 * np.pi * 180 * t) * 0.25
    noise = np.random.default_rng(1).standard_normal(len(t)) * 0.15
    gate = (np.sin(2 * np.pi * 3 * t) > 0).astype(np.float64)
    samples = (tone + noise) * gate
    peak = np.max(np.abs(samples)) + 1e-6
    return (samples / peak * 12000).astype(np.int16)


def capture(duplex, samples):
    duplex.start_record()
    duplex.play(samples)
    while duplex.playing():
        time.sleep(0.05)
    time.sleep(0.3)
    return duplex.stop_record()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "quiet"
    ensure_mic_boost()
    duplex = Duplex()
    try:
        duplex.start()
    except Exception as exc:
        save_result({"barge_in": False, "devices_together": False, "error": str(exc)})
        print(json.dumps({"pass": False, "devices_together": False, "error": str(exc)}))
        return 1

    clip = stimulus(12.0 if mode == "talk" else 4.0)
    print(f"MODE {mode}", flush=True)
    heard = capture(duplex, clip)
    duplex.stop()
    write_wav("/tmp/aec-near.wav", heard)
    write_wav("/tmp/aec-far.wav", clip)
    if len(heard) < SR:
        save_result({"barge_in": False, "devices_together": True, "error": "mic too short"})
        print(json.dumps({"pass": False, "error": "mic too short", "samples": int(len(heard))}))
        return 1

    report = best_erle(heard, clip)
    previous = load_result()
    if mode == "quiet":
        payload = {
            "devices_together": True,
            "erle_db": report["db"],
            "delay_ms": report["delay_ms"],
            "stretch": report["stretch"],
            "rate": report.get("rate", SR),
            "playback_only_pass": report["db"] >= 20.0,
            "quiet_residual_rms": None,
            "voice_above_echo_db": previous.get("voice_above_echo_db"),
            "barge_in": False,
        }
        # Residual of the aligned region is estimated from the reported ERLE.
        payload["quiet_residual_rms"] = rms(heard) / (10 ** (report["db"] / 20.0))
        save_result(payload)
        print(json.dumps({"pass": payload["playback_only_pass"], **payload}))
        return 0 if payload["playback_only_pass"] else 2

    from porch_audio import cancel, resample_i16

    rate = int(previous.get("rate") or SR)
    delay_ms = int(previous.get("delay_ms") or 0)
    near_r = resample_i16(heard, SR, rate)
    far_r = resample_i16(clip, SR, rate)
    limit = min(len(near_r), len(far_r))
    cleaned = cancel(near_r[:limit], far_r[:limit], rate, delay_ms)
    window = max(rate // 2, 1)
    hop = max(window // 4, 1)
    peaks = [
        rms(cleaned[start : start + window])
        for start in range(0, max(len(cleaned) - window, 1), hop)
    ]
    voice_rms = max(peaks) if peaks else 0.0
    quiet_rms = previous.get("quiet_residual_rms") or 1.0
    voice_db = 20.0 * np.log10((voice_rms + 1.0) / (quiet_rms + 1.0))
    playback_ok = bool(previous.get("playback_only_pass"))
    voice_ok = voice_db > 0.0
    payload = dict(previous)
    payload.update(
        {
            "voice_above_echo_db": voice_db,
            "voice_rms": voice_rms,
            "barge_in": playback_ok and voice_ok,
        }
    )
    save_result(payload)
    print(json.dumps({"pass": payload["barge_in"], "voice_above_echo_db": voice_db, "erle_db": payload.get("erle_db")}))
    return 0 if payload["barge_in"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
