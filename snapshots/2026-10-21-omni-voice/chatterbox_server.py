#!/usr/bin/env python3
"""Chatterbox-Turbo on the 5090. Built-in sample voice unless a reference path is sent."""

import io
import json
import os
import re
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from chatterbox.tts_turbo import ChatterboxTurboTTS

MODEL = None
LOAD_S = None
VOICE_REF = os.environ.get("VOICE_REF", "/voices/countess.wav")


def perform_tags(text):
    """The words chuckle and laugh are performances, not words to say."""

    def repl(match):
        if "chuck" in match.group(0).lower():
            return "[chuckle]"
        return "[laugh]"

    text = re.sub(
        r"\[(?:chuckles?|laughs?|laughing)\]|\b(?:chuckles|chuckle|laughs|laughing|laugh)\b",
        repl,
        text,
        flags=re.IGNORECASE,
    )
    return re.sub(r"(\[(?:chuckle|laugh)\])(?:\s*\1)+", r"\1", text)


def normalize(samples):
    """One smooth level for the whole line. No per-chunk gain, which pops."""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(audio))) + 1e-6
    return audio / peak * 0.95


def load():
    global MODEL, LOAD_S
    started = time.time()
    MODEL = ChatterboxTurboTTS.from_pretrained(device="cuda")
    LOAD_S = time.time() - started
    builtin = MODEL.conds is not None
    print(f"loaded in {LOAD_S:.1f}s sr={MODEL.sr} builtin={builtin}", flush=True)
    if not builtin:
        raise SystemExit("Chatterbox has no built-in sample voice")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        print(fmt % args, flush=True)

    def _send(self, code, body, content_type, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?", 1)[0] != "/health":
            self._send(404, b"not found", "text/plain")
            return
        body = json.dumps(
            {
                "ok": True,
                "load_s": LOAD_S,
                "sr": MODEL.sr,
                "voice_ref": VOICE_REF if os.path.exists(VOICE_REF) else None,
            }
        ).encode()
        self._send(200, body, "application/json")

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/speak":
            self._send(404, b"not found", "text/plain")
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(400, b"bad json", "text/plain")
            return
        text = perform_tags(str(payload.get("text", "")).strip())
        if not text:
            self._send(400, b"missing text", "text/plain")
            return
        ref = payload.get("audio_prompt_path") or (
            VOICE_REF if os.path.exists(VOICE_REF) else None
        )
        started = time.time()
        with torch.inference_mode():
            if ref:
                wav = MODEL.generate(text, audio_prompt_path=ref)
            else:
                wav = MODEL.generate(text)
        gen_s = time.time() - started
        samples = wav.detach().cpu().reshape(-1).numpy()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(MODEL.sr)
            handle.writeframes((normalize(samples) * 32767).astype(np.int16).tobytes())
        raw = buf.getvalue()
        print(f"spoke {gen_s:.2f}s bytes={len(raw)}", flush=True)
        self._send(200, raw, "audio/wav", {"X-Generate-Seconds": f"{gen_s:.3f}"})


if __name__ == "__main__":
    load()
    print("listening on 8001", flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8001), Handler).serve_forever()
