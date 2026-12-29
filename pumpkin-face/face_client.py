#!/usr/bin/env python3
"""
Control the pumpkin face from your voice pipeline.

    from face_client import FaceClient, LipSyncPlayer, MoodTagParser

    face = FaceClient()                 # UDP to 127.0.0.1:5005, never blocks
    face.state("thinking")              # while the LLM generates
    face.mood("sinister")               # or let MoodTagParser pull [mood:...] tags from LLM text
    face.trigger("laugh")               # laugh | scream | startle

    player = LipSyncPlayer(face, sample_rate=22050)
    player.play(pcm)                    # plays audio AND moves the mouth in sync

Messages are fire-and-forget JSON over UDP. If the face isn't running, nothing
breaks; the calls just do nothing.

Run `python3 face_client.py demo` with the face open to see everything work.
"""
import collections
import json
import math
import re
import socket
import threading
import time

import numpy as np

DEFAULT_ADDR = ("127.0.0.1", 5005)
MOODS = ("idle", "happy", "sinister", "angry", "scared", "sad", "sleepy")
TRIGGERS = ("laugh", "scream", "startle")
STATES = ("idle", "listening", "thinking", "talking", "sleeping")
VISEMES = ("closed", "slight", "wide", "round", "teeth", "bite")


# ------------------------------------------------------------------ audio ---
def to_mono_float(pcm):
    """bytes (int16 LE), int or float numpy arrays -> mono float32 in [-1, 1]."""
    if isinstance(pcm, (bytes, bytearray, memoryview)):
        a = np.frombuffer(pcm, dtype=np.int16)
    else:
        a = np.asarray(pcm)
    if a.dtype.kind == "i":
        a = a.astype(np.float32) / float(np.iinfo(a.dtype).max + 1)
    elif a.dtype.kind == "u":
        info = np.iinfo(a.dtype)
        a = (a.astype(np.float32) - (info.max + 1) / 2) / ((info.max + 1) / 2)
    else:
        a = a.astype(np.float32, copy=False)
    if a.ndim == 2:
        a = a.mean(axis=1)
    return a


def levels(pcm, sample_rate, fps=60, floor_db=-50.0, ceil_db=-12.0):
    """Mouth-open levels (0..1) at `fps` from audio, using a dB scale."""
    x = to_mono_float(pcm)
    hop = max(1, int(round(sample_rate / fps)))
    n = int(math.ceil(len(x) / hop))
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    x = np.pad(x, (0, n * hop - len(x)))
    rms = np.sqrt(np.mean(x.reshape(n, hop) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    return np.clip((db - floor_db) / (ceil_db - floor_db), 0, 1).astype(np.float32)


# ----------------------------------------------------------------- client ---
class FaceClient:
    """Fire-and-forget UDP control. All methods are safe to call from any thread."""

    def __init__(self, host=DEFAULT_ADDR[0], port=DEFAULT_ADDR[1]):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)

    def send(self, msg):
        try:
            self.sock.sendto(json.dumps(msg, separators=(",", ":")).encode("utf-8"), self.addr)
        except OSError:
            pass  # face not running or buffer full: never stall the pipeline

    # mood / state / triggers
    def mood(self, name, hold=None):
        """Loop a mood until changed. hold=seconds before returning to idle (None = face default)."""
        m = {"type": "mood", "name": name}
        if hold is not None:
            m["hold"] = hold
        self.send(m)

    def state(self, name):
        """idle | listening | thinking | talking | sleeping."""
        self.send({"type": "state", "name": name})

    def trigger(self, name, duration=None):
        """One-shot: laugh | scream | startle. Returns to the current mood afterwards."""
        m = {"type": "trigger", "name": name}
        if duration:
            m["duration"] = duration
        self.send(m)

    def laugh(self, duration=None):
        self.trigger("laugh", duration)

    def scream(self, duration=None):
        self.trigger("scream", duration)

    def startle(self, duration=None):
        self.trigger("startle", duration)

    def look(self, x, y, hold=2.0):
        """Point the eyes. x,y in -1..1 (e.g. from your camera's person box)."""
        self.send({"type": "look", "x": x, "y": y, "hold": hold})

    def config(self, **kw):
        """Live tuning: amp_delay_ms, speak_gain, mood_timeout, sleep_after, default_mood, hud."""
        self.send(dict(type="config", **kw))

    def dispatch(self, event):
        """Send an event dict produced by MoodTagParser."""
        self.send(event)

    # speech. `at` is time.monotonic() on this machine (same clock as the face).
    def amp(self, level, at=None):
        m = {"type": "amp", "v": round(float(level), 3)}
        if at is not None:
            m["t"] = at
        self.send(m)

    def viseme(self, name, at=None):
        """closed | slight | wide | round | teeth | bite (aliases like 'aa', 'oo', 'f' work too)."""
        m = {"type": "viseme", "name": name}
        if at is not None:
            m["t"] = at
        self.send(m)

    def visemes(self, seq, start_at=None):
        """seq = [(seconds_from_start, name), ...], e.g. from TTS phoneme timings."""
        self.send({"type": "visemes", "seq": [[round(float(o), 3), n] for o, n in seq],
                   "t": start_at if start_at is not None else time.monotonic()})

    def envelope(self, pcm, sample_rate, start_at=None, fps=60):
        """Pre-send the whole mouth track for audio that starts playing at `start_at`.

        Use this when something else plays the audio (aplay, pygame, a TTS
        library). Pass the monotonic time playback will start, or None for now.
        """
        vals = np.append(levels(pcm, sample_rate, fps), 0.0)  # trailing 0 closes the mouth
        t0 = start_at if start_at is not None else time.monotonic()
        step = 240  # keep datagrams small
        for i in range(0, len(vals), step):
            chunk = [round(float(v), 3) for v in vals[i:i + step]]
            self.send({"type": "env", "fps": fps, "t": t0 + i / fps, "values": chunk})
        return len(vals) / fps  # duration in seconds


# ----------------------------------------------------------------- player ---
class LipSyncPlayer:
    """Plays PCM through sounddevice and drives the mouth from the exact samples
    being played, timed to when they reach the speaker (DAC time).

    Works with whole clips (play) or streaming TTS chunks (feed + wait).
    Needs: pip install sounddevice  (and apt install libportaudio2)
    """

    def __init__(self, face, sample_rate=22050, device=None, blocksize=512):
        import sounddevice as sd  # imported here so FaceClient works without it

        self.face = face
        self.sr = sample_rate
        self._buf = collections.deque()
        self._lock = threading.Lock()
        self._idle = threading.Event()
        self._idle.set()
        self._was_loud = False
        self._stream = sd.OutputStream(samplerate=sample_rate, channels=1, dtype="float32",
                                       blocksize=blocksize, device=device, callback=self._callback)
        self._stream.start()

    def feed(self, pcm):
        """Queue audio (int16 bytes, int or float array). Returns immediately."""
        x = to_mono_float(pcm)
        if not len(x):
            return
        with self._lock:
            self._buf.append(x.copy())
            self._idle.clear()

    def play(self, pcm):
        """Queue audio and block until it has finished playing."""
        self.feed(pcm)
        self.wait()

    def wait(self, timeout=None):
        return self._idle.wait(timeout)

    def stop(self):
        """Barge-in: drop queued audio immediately."""
        with self._lock:
            self._buf.clear()
        self.face.amp(0.0)

    def close(self):
        self._stream.stop()
        self._stream.close()

    def _callback(self, outdata, frames, time_info, status):
        out = outdata[:, 0]
        filled = 0
        with self._lock:
            while filled < frames and self._buf:
                chunk = self._buf[0]
                n = min(frames - filled, len(chunk))
                out[filled:filled + n] = chunk[:n]
                if n == len(chunk):
                    self._buf.popleft()
                else:
                    self._buf[0] = chunk[n:]
                filled += n
            empty = not self._buf
        if filled < frames:
            out[filled:] = 0.0

        # When will this block actually leave the speaker?
        delay = time_info.outputBufferDacTime - time_info.currentTime
        if not (0.0 <= delay < 1.0):
            delay = self._stream.latency if isinstance(self._stream.latency, float) else 0.05
        if filled or self._was_loud:
            vals = levels(out, self.sr, fps=max(1, self.sr / 256))  # ~86 updates/s
            self.face.send({"type": "env", "fps": self.sr / 256, "t": time.monotonic() + delay,
                            "values": [round(float(v), 3) for v in vals]})
            self._was_loud = bool(filled)
        if empty and filled == 0:
            self._idle.set()


# ----------------------------------------------------------------- parser ---
TAG_RE = re.compile(r"\[\s*(?:(mood)\s*:\s*([a-zA-Z_]+)|(laugh|scream|startle))\s*\]", re.I)


class MoodTagParser:
    """Strips [mood:x], [laugh], [scream], [startle] tags out of streamed LLM text.

    feed(chunk) returns an ordered list of ("text", str) and ("event", dict).
    Fire each event when the TTS reaches it (or just immediately), and send
    only the text to TTS. Tags split across chunks are handled.
    """

    def __init__(self, moods=MOODS, max_tag_len=24):
        self.moods = set(moods) | {"devious", "evil", "neutral", "surprised", "laughing"}
        self.max_tag_len = max_tag_len
        self._buf = ""

    def feed(self, chunk):
        self._buf += chunk
        out, pos = [], 0
        for m in TAG_RE.finditer(self._buf):
            if m.start() > pos:
                out.append(("text", self._buf[pos:m.start()]))
            if m.group(1):
                name = m.group(2).lower()
                if name in self.moods:
                    out.append(("event", {"type": "mood", "name": name}))
            else:
                out.append(("event", {"type": "trigger", "name": m.group(3).lower()}))
            pos = m.end()
        rest = self._buf[pos:]
        cut = rest.rfind("[")
        if cut != -1 and "]" not in rest[cut:] and len(rest) - cut <= self.max_tag_len:
            if cut:
                out.append(("text", rest[:cut]))
            self._buf = rest[cut:]  # maybe the start of a tag; wait for more
        else:
            if rest:
                out.append(("text", rest))
            self._buf = ""
        return out

    def flush(self):
        """Call at end of stream; returns leftover text (an unfinished '[...')."""
        rest, self._buf = self._buf, ""
        return [("text", rest)] if rest else []


def strip_tags(text):
    return re.sub(r"\s{2,}", " ", TAG_RE.sub("", text)).strip()


# The line to add to your LLM's system prompt.
SYSTEM_PROMPT_SNIPPET = """\
You are a talking jack-o'-lantern on a front porch. Your face shows emotions.
Start every reply with one mood tag, and change moods mid-reply if it fits:
[mood:idle] [mood:happy] [mood:sinister] [mood:angry] [mood:scared] [mood:sad] [mood:sleepy]
One-shot actions you may use sparingly, at most one per reply: [laugh] [scream] [startle]
Use [scream] only for teens or adults who ask to be scared, never for small children.
Tags are silent; never read them aloud or explain them. Keep replies to 1-3 short sentences.
"""


# ------------------------------------------------------------------- demo ---
def _babble(seconds, sr=22050, seed=0):
    """Syllable-like test tone so the demo works without TTS."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    env = np.zeros_like(t)
    cur = 0.0
    while cur < seconds:
        d = rng.uniform(0.11, 0.25)
        i0, i1 = int(cur * sr), min(len(t), int((cur + d) * sr))
        env[i0:i1] = np.sin(np.linspace(0, np.pi, i1 - i0)) * rng.uniform(0.4, 1.0)
        cur += d + (rng.uniform(0.2, 0.45) if rng.random() < 0.2 else rng.uniform(0.02, 0.06))
    return (0.3 * env * np.sin(2 * np.pi * 140 * t * (1 + 0.1 * np.sin(2 * np.pi * 3 * t)))).astype(np.float32)


def demo(audio=False):
    face = FaceClient()
    player = None
    if audio:
        try:
            player = LipSyncPlayer(face)
        except Exception as e:  # noqa: BLE001
            print("No audio output, mouth only:", e)

    def speak(sec):
        pcm = _babble(sec)
        if player:
            player.play(pcm)
        else:
            time.sleep(face.envelope(pcm, 22050))

    steps = [("idle", None, 2.5), ("happy", None, 2.0), (None, "laugh", 0), ("sinister", None, 3.0),
             ("angry", None, 2.5), (None, "scream", 0), ("scared", None, 2.0), (None, "startle", 0),
             ("sad", None, 2.0), ("idle", None, 0)]
    for mood, trig, talk in steps:
        print("->", mood or trig)
        if mood:
            face.mood(mood)
        if trig:
            face.trigger(trig)
            time.sleep(2.8)
        if talk:
            speak(talk)
        time.sleep(0.6)
    face.state("thinking")
    print("-> thinking")
    time.sleep(2.5)
    face.state("listening")
    print("-> listening")
    time.sleep(2.0)
    face.state("idle")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        demo(audio="--audio" in sys.argv)
    elif len(sys.argv) > 2:
        FaceClient().send({"type": sys.argv[1], "name": sys.argv[2]})  # e.g. mood angry
    else:
        print("usage: face_client.py demo [--audio] | <mood|state|trigger> <name>")
