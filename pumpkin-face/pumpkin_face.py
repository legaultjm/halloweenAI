#!/usr/bin/env python3
"""
Procedural jack-o'-lantern face for an LLM porch character.

Draws the face from shapes every frame (no image assets), so it is light on
memory and blends smoothly between moods. Controlled by tiny JSON messages over
UDP on localhost (see face_client.py and README.md).

Run:
    python3 pumpkin_face.py                 # fullscreen, native resolution
    python3 pumpkin_face.py --windowed      # 800x480 window for development
    python3 pumpkin_face.py --demo --hud    # cycle through everything

Keys (for testing): 1-7 moods, L laugh, S scream, T startle, Space fake talk,
Q/W/E idle/listening/thinking, H HUD, D demo, Esc quit.
"""
import argparse
import bisect
import json
import math
import os
import random
import socket
import sys
import time

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

# Design space. Everything is laid out in a 1024x600 box centered on screen,
# then scaled to fit the real display (800x480 -> scale 0.78).
DW, DH = 1024, 600

# Look numbers live in templates/<name>.json. load_template() fills these.
BASE = {}
MOODS = {}
MOOD_KEYS = []
LAUGH_POSE = {}
SCREAM_POSE = {}
STARTLE_POSE = {}
TRIGGERS = {}
VISEMES = {}

ALIASES = {
    "neutral": "idle", "calm": "idle", "devious": "sinister", "evil": "sinister",
    "sly": "sinister", "mad": "angry", "surprised": "scared", "afraid": "scared",
    "fear": "scared", "joy": "happy", "laughing": "laugh", "tired": "sleepy",
    "screaming": "scream", "jump": "startle",
}
STATES = ("idle", "listening", "thinking", "talking", "sleeping")
STATE_ALIASES = {"speaking": "talking", "listen": "listening", "think": "thinking", "asleep": "sleeping"}
VISEME_ALIASES = {
    "sil": "closed", "rest": "closed", "m": "closed", "b": "closed", "p": "closed", "mbp": "closed",
    "slightly_open": "slight", "small": "slight", "open": "wide", "aa": "wide", "ah": "wide", "a": "wide",
    "o": "round", "oo": "round", "ow": "round", "uw": "round", "w": "round",
    "e": "teeth", "ee": "teeth", "iy": "teeth", "eh": "teeth", "s": "teeth",
    "f": "bite", "v": "bite", "fv": "bite", "lip_bite": "bite",
}

# Memory guard: speech queues are bounded and only accept the near future.
MAX_QUEUE = 2000          # ~20 s of mouth levels at 86/s
MAX_LOOKAHEAD = 30.0      # seconds; anything scheduled further out is dropped


def _push(q, due, item, now):
    if due - now > MAX_LOOKAHEAD:
        return
    if len(q) >= MAX_QUEUE:
        q.pop(0)
    bisect.insort(q, (due, item))


TAU = dict(eye_open=0.09, cheek=0.12, eye_scale=0.14, r=0.3, g=0.3, b=0.3, bright=0.25,
           flicker=0.4, tremble=0.3, gaze_x=0.5, gaze_y=0.5, mouth_open=0.1, smile=0.16,
           skew=0.25, mouth_shift=0.3, teeth=0.2)

UPPER_TEETH = [(-0.46, -0.27), (0.20, 0.39)]
LOWER_TEETH = [(-0.12, 0.10)]
_rng = random.Random(77)
MOUTH_JIT = [_rng.uniform(-0.5, 0.5) for _ in range(64)]
EYE_TRI = [(0.12, -1.0), (1.0, 0.62), (-1.0, 0.62)]
NOSE_TRI = [(0.0, -1.0), (1.0, 0.8), (-1.0, 0.8)]


def load_template(name):
    """Load a face look. A witch is another file with the same mood and trigger names."""
    global BASE, MOODS, MOOD_KEYS, LAUGH_POSE, SCREAM_POSE, STARTLE_POSE, TRIGGERS, VISEMES
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", f"{name}.json")
    if not os.path.isfile(path):
        raise SystemExit(f"face template not found: {path}")
    with open(path) as handle:
        data = json.load(handle)
    if data.get("shell") != "pumpkin":
        raise SystemExit(f"template {name!r} uses shell {data.get('shell')!r}, which is not drawn yet")
    BASE = dict(data["base"])
    MOODS = {key: dict(value) for key, value in data["moods"].items()}
    MOOD_KEYS = list(MOODS)
    TRIGGERS = {}
    poses = {}
    for key, spec in data["triggers"].items():
        TRIGGERS[key] = float(spec["seconds"])
        poses[key] = dict(spec["pose"])
    LAUGH_POSE = poses["laugh"]
    SCREAM_POSE = poses["scream"]
    STARTLE_POSE = poses["startle"]
    VISEMES = {key: dict(value) for key, value in data["visemes"].items()}
    print(f"[face] template {data.get('name', name)}", file=sys.stderr)


load_template("pumpkin")


def clamp(v, a=0.0, b=1.0):
    return a if v < a else b if v > b else v


def lerp(a, b, t):
    return a + (b - a) * t


def smooth_k(dt, tau):
    return 1.0 - math.exp(-dt / max(tau, 1e-4))


def blend(p, pose, k):
    for key, val in pose.items():
        p[key] = lerp(p[key], val, k)


def clip_polygon(subject, clip):
    """Sutherland-Hodgman: clip any simple polygon by a convex one."""
    n = len(clip)
    area = sum(clip[i][0] * clip[(i + 1) % n][1] - clip[(i + 1) % n][0] * clip[i][1] for i in range(n))
    sgn = 1.0 if area > 0 else -1.0
    out = list(subject)
    for i in range(n):
        ax, ay = clip[i]
        bx, by = clip[(i + 1) % n]

        def inside(p):
            return sgn * ((bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)) >= 0

        def cross(p, q):
            x1, y1 = p
            x2, y2 = q
            den = (x1 - x2) * (ay - by) - (y1 - y2) * (ax - bx)
            if abs(den) < 1e-12:
                return q
            t = ((x1 - ax) * (ay - by) - (y1 - ay) * (ax - bx)) / den
            return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))

        inp, out = out, []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            if inside(e):
                if not inside(s):
                    out.append(cross(s, e))
                out.append(e)
            elif inside(s):
                out.append(cross(s, e))
            s = e
    return out


def shade(col, k):
    """Scale a color by light level; above 1.0 it heats toward white."""
    if k <= 1.0:
        return [c * k for c in col]
    w = min(1.0, (k - 1.0) * 0.6)
    return [min(255.0, lerp(c, 255.0, w)) for c in col]


class FakeTalk:
    """Syllable-like amplitude for testing without TTS."""

    def __init__(self):
        self.syl = []

    def start(self, seconds, t):
        self.syl = []
        cur, end = t, t + seconds
        while cur < end:
            dur = random.uniform(0.11, 0.25)
            self.syl.append((cur, cur + dur, random.uniform(0.45, 1.0)))
            cur += dur + (random.uniform(0.22, 0.48) if random.random() < 0.18 else random.uniform(0.015, 0.06))

    def level(self, t):
        while self.syl and self.syl[0][1] < t:
            self.syl.pop(0)
        if not self.syl:
            return None
        t0, t1, peak = self.syl[0]
        if t < t0:
            return 0.0
        return peak * math.sin(math.pi * (t - t0) / (t1 - t0)) ** 0.8


class Face:
    def __init__(self, args):
        self.args = args
        self.amp_delay = args.amp_delay_ms / 1000.0
        self.speak_gain = args.speak_gain
        self.mood_timeout = args.mood_timeout
        self.sleep_after = args.sleep_after
        self.default_mood = "idle"
        self.show_hud = args.hud
        self.demo = args.demo
        self.fx = args.fx

        pygame.display.init()
        flags = 0 if args.windowed else pygame.FULLSCREEN
        size = args.size
        if args.windowed:
            if not size:
                size = (800, 480)
        else:
            # KMS rejects a sized window. (0, 0) takes the panel's current mode.
            size = (0, 0)
        self.screen = pygame.display.set_mode(size, flags)
        pygame.display.set_caption("Pumpkin Face")
        pygame.mouse.set_visible(bool(args.windowed))
        self.W, self.H = self.screen.get_size()
        self.SC = min(self.W / DW, self.H / DH)

        W, H = self.W, self.H
        self.feat = pygame.Surface((W, H)).convert()
        self.mask = pygame.Surface((W, H)).convert()
        self._build_light_field()
        self._build_skin()
        self.font = None

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((args.host, args.port))
        self.sock.setblocking(False)

        t = time.monotonic()
        self.mood, self.mood_until, self.state = "idle", math.inf, "idle"
        self.last_activity = t
        self.trig_name, self.trig_start, self.trig_dur = None, -1e9, 0.0
        self.look = None
        self.cur = dict(BASE)
        self.amp_q = []  # sorted list of (due, level)
        self.vis_q = []  # sorted list of (due, name)
        self.last_amp, self.last_amp_at, self.env = 0.0, -1e9, 0.0
        self.vis = dict(open=1.0, width=1.0, round=None, teeth=None)
        self.vis_at = -1e9
        self.vis_cur = dict(open=1.0, width=1.0, round=0.85, teeth=1.0)
        self.gaze = dict(x=0.0, y=0.0, tx=0.0, ty=0.0, next=t)
        self.blink = dict(start=-1e9, dur=0.14, next=t + 2.0)
        self.micro = dict(start=-1e9, next=t + 8.0)
        self.fl = dict(v=1.0, nt=0.0, dip=0.0, next_dip=t + 2.0, wx=0.0, wy=0.0)
        self.fake = FakeTalk()
        self.demo_i, self.demo_next = -1, 0.0
        self.fps_est, self.frames, self.fps_t = 0.0, 0, t

    # ------------------------------------------------------------ setup ---
    def _build_light_field(self):
        """Candle falloff and hot spot, 2x the screen so they can shift with gaze.

        Falloff is per channel so far-away edges (mouth corners) go deeper red.
        """
        W, H = self.W, self.H
        xs = (np.arange(2 * W, dtype=np.float32) - W)[:, None]
        ys = (np.arange(2 * H, dtype=np.float32) - H)[None, :]
        d = np.clip(np.sqrt(xs * xs + ys * ys) / (560.0 * self.SC), 0, 1)
        stops = [0.0, 0.25, 0.65, 1.0]
        self.falloff = pygame.Surface((2 * W, 2 * H)).convert()
        px = pygame.surfarray.pixels3d(self.falloff)
        for ch, v in enumerate(([255, 250, 200, 130], [255, 235, 135, 70], [255, 220, 110, 50])):
            px[:, :, ch] = np.interp(d, stops, v).astype(np.uint8)
        del px
        self.hotspot = pygame.Surface((2 * W, 2 * H)).convert()
        px = pygame.surfarray.pixels3d(self.hotspot)
        hot = (np.clip(1 - d / 0.32, 0, 1) ** 1.6 * 110).astype(np.uint8)
        for ch in range(3):
            px[:, :, ch] = hot
        del px, hot, d, xs, ys

    def _build_skin(self):
        """Dim ribbed pumpkin skin lit from inside; tinted per frame."""
        W, H, SC = self.W, self.H, self.SC
        x = (np.arange(W, dtype=np.float32) - W / 2)[:, None] / SC
        y = (np.arange(H, dtype=np.float32) - H / 2)[None, :] / SC
        yy = np.clip(y / 360.0, -0.98, 0.98)
        u = x / (520.0 * np.sqrt(1 - yy * yy))           # rib coordinate, bends at top/bottom
        ribs = 0.55 + 0.45 * np.cos(u * math.pi * 4.5) ** 2
        crease = 1.0 - 0.6 * np.exp(-((np.mod(u * 4.5 + 0.5, 1.0) - 0.5) ** 2) / 0.002)
        fall = np.exp(-((x / 430.0) ** 2 + ((y - 20) / 300.0) ** 2))
        edge = np.clip(1.15 - np.sqrt((x / 560.0) ** 2 + (y / 340.0) ** 2), 0, 1)
        g = np.clip(ribs * crease * fall * edge * 70.0, 0, 255).astype(np.uint8)
        full = pygame.Surface((W, H)).convert()
        pygame.surfarray.blit_array(full, np.repeat(g[:, :, None], 3, axis=2))
        # The skin is soft anyway, so keep it at 1/8 size and let the glow pass upscale it.
        self.small_size = (max(8, W // 8), max(8, H // 8))
        self.skin = pygame.transform.smoothscale(full, self.small_size)

    # ---------------------------------------------------------- control ---
    def handle(self, msg, t):
        if isinstance(msg, list):
            for m in msg:
                self.handle(m, t)
            return
        if not isinstance(msg, dict):
            return
        kind = msg.get("type")
        if kind == "amp":
            due = float(msg.get("t", t)) + self.amp_delay
            _push(self.amp_q, due, clamp(float(msg.get("v", 0))), t)
        elif kind == "env":
            fps = float(msg.get("fps", 60)) or 60.0
            start = float(msg.get("t", t)) + self.amp_delay
            for i, v in enumerate(msg.get("values", ())):
                _push(self.amp_q, start + i / fps, clamp(float(v)), t)
        elif kind == "viseme":
            due = float(msg.get("t", t)) + self.amp_delay
            _push(self.vis_q, due, str(msg.get("name", msg.get("v", ""))), t)
        elif kind == "visemes":  # {"seq": [[seconds, name], ...], "t": start}
            start = float(msg.get("t", t)) + self.amp_delay
            for off, name in msg.get("seq", ()):
                _push(self.vis_q, start + float(off), str(name), t)
        elif kind == "mood":
            self.set_mood(msg.get("name", msg.get("mood")), msg.get("hold"), t)
        elif kind == "state":
            self.set_state(msg.get("name", msg.get("state")), t)
        elif kind == "trigger":
            when = float(msg["t"]) if msg.get("t") is not None else t
            self.trigger(msg.get("name"), msg.get("duration"), when)
        elif kind == "look":
            self.look = (clamp(float(msg.get("x", 0)), -1, 1), clamp(float(msg.get("y", 0)), -1, 1),
                         t + float(msg.get("hold", 2.0)))
            self.last_activity = t
        elif kind == "config":
            if "amp_delay_ms" in msg:
                self.amp_delay = float(msg["amp_delay_ms"]) / 1000.0
            if "speak_gain" in msg:
                self.speak_gain = float(msg["speak_gain"])
            if "mood_timeout" in msg:
                self.mood_timeout = float(msg["mood_timeout"])
            if "sleep_after" in msg:
                self.sleep_after = float(msg["sleep_after"])
            if "default_mood" in msg and msg["default_mood"] in MOODS:
                self.default_mood = msg["default_mood"]
            if "hud" in msg:
                self.show_hud = bool(msg["hud"])

    def set_mood(self, name, hold, t):
        name = str(name or "").lower().strip()
        name = ALIASES.get(name, name)
        if name in TRIGGERS:
            self.trigger(name, None, t)
            if name == "laugh":
                name = "happy"
            else:
                return
        if name not in MOODS and (name in STATES or name in STATE_ALIASES):
            self.set_state(name, t)  # "listening"/"talking"/"thinking" sent as moods
            return
        if name not in MOODS:
            print(f"[face] unknown mood {name!r}", file=sys.stderr)
            return
        self.mood = name
        d = float(hold) if hold is not None else (0 if name == self.default_mood else self.mood_timeout)
        self.mood_until = t + d if d > 0 else math.inf
        self.last_activity = t

    def set_state(self, name, t):
        name = str(name or "").lower().strip()
        name = STATE_ALIASES.get(name, name)
        if name in STATES:
            self.state = name
            self.last_activity = t

    def trigger(self, name, duration, t):
        name = ALIASES.get(str(name or "").lower().strip(), str(name or "").lower().strip())
        if name in ("stop", "clear"):
            self.trig_name = None
            self.amp_q.clear()
            self.vis_q.clear()
            self.last_amp = 0.0
            self.last_amp_at = t
            self.env = 0.0
            return
        if name not in TRIGGERS:
            print(f"[face] unknown trigger {name!r}", file=sys.stderr)
            return
        self.trig_name, self.trig_start = name, t
        self.trig_dur = float(duration) if duration else TRIGGERS[name]
        self.last_activity = t

    def trigger_k(self, t):
        if not self.trig_name:
            return None, 0.0, 0.0
        x = t - self.trig_start
        d = self.trig_dur
        if x < 0 or x > d:
            return None, 0.0, 0.0
        if self.trig_name == "laugh":
            fade = max(0.12, min(0.45, d * 0.4))
            k = min(1.0, x / 0.08, (d - x) / fade)
        elif self.trig_name == "scream":
            k = min(1.0, x / 0.06, (d - x) / 0.5)
        else:  # startle: instant jump, slow settle
            k = x / 0.04 if x < 0.04 else (1 - (x - 0.04) / (d - 0.04)) ** 1.6
        return self.trig_name, clamp(k), x

    def set_viseme(self, name, t):
        name = name.lower().strip()
        name = VISEME_ALIASES.get(name, name)
        v = VISEMES.get(name)
        if v:
            self.vis = dict(open=v["open"], width=v["width"], round=v.get("round"), teeth=v.get("teeth"))
            self.vis_at = t

    # ------------------------------------------------------------- demo ---
    DEMO = [
        dict(mood="idle", talk=3.2, hold=4.2), dict(mood="happy", talk=2.6, hold=3.4),
        dict(trigger="laugh", hold=3.0), dict(mood="sinister", talk=3.4, hold=4.6),
        dict(mood="angry", talk=3.0, hold=3.8), dict(trigger="scream", hold=2.8),
        dict(mood="scared", talk=2.2, hold=3.2), dict(trigger="startle", hold=1.8),
        dict(mood="sad", talk=2.4, hold=3.4), dict(mood="idle", state="thinking", hold=3.0),
        dict(state="listening", hold=2.5), dict(mood="sleepy", hold=4.0),
    ]

    def run_demo(self, t):
        if t < self.demo_next:
            return
        self.demo_i = (self.demo_i + 1) % len(self.DEMO)
        s = self.DEMO[self.demo_i]
        self.set_state(s.get("state", "idle"), t)
        if "mood" in s:
            self.set_mood(s["mood"], 0, t)
        if "trigger" in s:
            self.trigger(s["trigger"], None, t)
        if "talk" in s:
            self.fake.start(s["talk"], t)
        self.demo_next = t + s["hold"]

    # ----------------------------------------------------------- update ---
    def update(self, t, dt):
        while True:
            try:
                data, _ = self.sock.recvfrom(65535)
            except (BlockingIOError, InterruptedError):
                break
            except OSError:
                break
            try:
                self.handle(json.loads(data.decode("utf-8")), t)
            except (ValueError, TypeError, KeyError) as e:
                print(f"[face] bad message: {e}", file=sys.stderr)

        if self.demo:
            self.run_demo(t)

        while self.amp_q and self.amp_q[0][0] <= t:
            _, self.last_amp = self.amp_q.pop(0)
            self.last_amp_at = t
        while self.vis_q and self.vis_q[0][0] <= t:
            self.set_viseme(self.vis_q.pop(0)[1], t)
        fv = self.fake.level(t)
        if fv is not None:
            self.last_amp, self.last_amp_at = fv, t

        target = 0.0 if t - self.last_amp_at > 0.22 else self.last_amp
        self.env += (target - self.env) * smooth_k(dt, 0.025 if target > self.env else 0.075)
        if self.env > 0.03:
            self.last_activity = t

        if t > self.mood_until:
            self.mood, self.mood_until = self.default_mood, math.inf

        state = self.state
        if state == "talking" and self.env < 0.02 and t - self.last_amp_at > 1.5:
            state = "idle"  # talking is mostly inferred from audio
        asleep = state == "sleeping" or (
            self.sleep_after > 0 and state == "idle" and self.trig_name is None
            and t - self.last_activity > self.sleep_after)
        mood = "sleepy" if asleep else self.mood
        self.eff_mood, self.asleep = mood, asleep

        tgt = dict(BASE)
        tgt.update(MOODS.get(mood, {}))
        if not asleep:
            if state == "thinking":
                tgt["eye_open"] *= 0.86
                tgt["mouth_shift"] = 0.32
                tgt["smile"] *= 0.6
                tgt["skew"] += 0.2
                tgt["mouth_open"] = min(tgt["mouth_open"], 0.05)
                tgt["flicker"] *= 1.3
            elif state == "listening":
                tgt["eye_scale"] *= 1.06
                tgt["eye_open"] = min(1.0, tgt["eye_open"] * 1.12)
                tgt["bright"] *= 1.05
        for k, v in tgt.items():
            self.cur[k] += (v - self.cur[k]) * smooth_k(dt, TAU.get(k, 0.15))

        self._update_gaze(t, dt, mood, state, asleep)
        self._update_blink(t, mood)
        self._update_flicker(t, dt)
        if self.trig_name and t - self.trig_start > self.trig_dur:
            self.trig_name = None

        # viseme shape (falls back to neutral 200 ms after the last viseme)
        live = t - self.vis_at < 0.2
        vk = smooth_k(dt, 0.05)
        vc = self.vis_cur
        vc["open"] += ((self.vis["open"] if live else 1.0) - vc["open"]) * vk
        vc["width"] += ((self.vis["width"] if live else 1.0) - vc["width"]) * vk
        rt = self.vis["round"] if live and self.vis["round"] is not None else self.cur["round"]
        tt = self.vis["teeth"] if live and self.vis["teeth"] is not None else self.cur["teeth"]
        vc["round"] += (rt - vc["round"]) * vk
        vc["teeth"] += (tt - vc["teeth"]) * vk
        self.vis_live = live

    def _update_gaze(self, t, dt, mood, state, asleep):
        g = self.gaze
        tau = 0.07
        if self.look and t < self.look[2]:
            g["tx"], g["ty"] = self.look[0], self.look[1]
        elif state == "thinking" and not asleep:
            g["tx"], g["ty"] = 0.6 + 0.08 * math.sin(t * 1.4), -0.6 + 0.05 * math.sin(t * 1.1)
            tau = 0.25
        elif mood == "sinister":
            g["tx"], g["ty"] = 0.75 * math.sin(t * 0.7), 0.05
            tau = 0.35
        elif t > g["next"]:
            r = 0.22 if state == "listening" else 0.15 if asleep else 0.6
            g["tx"], g["ty"] = random.uniform(-r, r), random.uniform(-r * 0.5, r * 0.5)
            g["next"] = t + (random.uniform(3, 7) if asleep else random.uniform(1.2, 3.8))
        k = smooth_k(dt, tau)
        g["x"] += (g["tx"] + self.cur["gaze_x"] - g["x"]) * k
        g["y"] += (g["ty"] + self.cur["gaze_y"] - g["y"]) * k

    def _update_blink(self, t, mood):
        b = self.blink
        if t >= b["next"]:
            b["start"] = t
            b["dur"] = 0.42 if mood == "sleepy" else random.uniform(0.12, 0.17)
            if random.random() < 0.15:
                b["next"] = t + b["dur"] + 0.09  # double blink
            else:
                b["next"] = t + random.uniform(2.2, 6.0) * (1.6 if mood == "angry" else 1.0)

    def blink_open(self, t):
        b = self.blink
        p = (t - b["start"]) / b["dur"]
        if p < 0 or p > 1:
            return 1.0
        c = p / 0.4 if p < 0.4 else 1 - (p - 0.4) / 0.6
        return 1.0 - c

    def _update_flicker(self, t, dt):
        f = self.fl
        amt = self.cur["flicker"]
        f["nt"] += (random.random() - 0.5) * dt * 6
        f["nt"] *= math.exp(-dt * 3)
        if t > f["next_dip"]:
            f["dip"] = random.uniform(0.12, 0.28)
            f["next_dip"] = t + random.uniform(1.5, 6.0)
        f["dip"] *= math.exp(-dt * 9)
        f["v"] = 1 + amt * (0.045 * math.sin(t * 7.3) + 0.03 * math.sin(t * 12.9 + 1.3)
                            + 0.03 * math.sin(t * 23.1 + 0.4) + f["nt"] * 0.5 - f["dip"])
        f["wx"] = amt * (6 * math.sin(t * 3.1) + 4 * math.sin(t * 7.7))
        f["wy"] = amt * 4 * math.sin(t * 2.3 + 1)

    # ------------------------------------------------------------ shapes ---
    def eye_poly(self, P, side, gx, gy):
        inward = 1.0 if side < 0 else -1.0  # local +x always points toward the nose
        s = P["eye_scale"]
        cx, cy = side * 200 + gx * 12, -105 + gy * 9
        w = h = 118 * s
        op = clamp(P["eye_open"], 0, 1.2)
        close_y, top, bot = 0.28, [], []
        for i in range(11):
            x = -1.4 + 2.8 * i / 10
            brow = P["brow_y"] + P["brow_slope"] * x
            low = 0.72 - P["cheek"] * 1.45 * (1 - min(1.0, x * x))
            yt, yb = lerp(close_y, brow, op), lerp(close_y, low, op)
            if yb < yt:
                yt = yb = (yt + yb) / 2
            top.append((x, yt))
            bot.append((x, yb))
        lid = top + bot[::-1]
        poly = clip_polygon(lid, EYE_TRI)
        return [(cx + x * w * inward, cy + y * h) for x, y in poly]

    def nose_poly(self, P, gx):
        w, h = 38 * P["nose"], 36 * (0.9 + 0.1 * P["nose"])
        return [(gx * 6 + x * w, 12 + y * h) for x, y in NOSE_TRI]

    def mouth_poly(self, P, mo, gx, gy):
        cx, cy = P["mouth_shift"] * 70 + gx * 5, 150 + gy * 4
        hw = 290 * mo["width"]
        gap = 8 + mo["open"] * 165
        smile, skew, rnd = P["smile"], P["skew"], mo["round"]
        grin, frown = max(0.0, smile), max(0.0, -smile)

        def yc(x):
            return -smile * 55 * x * x + skew * 38 * x

        def env(x):
            return max(0.0, 1 - x * x) ** rnd

        def yu(x):
            return yc(x) - (gap * 0.38 * env(x) + frown * 24 * (1 - x * x))

        def yl(x):
            return yc(x) + gap * 0.62 * env(x) + grin * 26 * max(0.0, 1 - x * x) ** 0.9

        tooth_h = 24 * mo["teeth"]

        def th(a, b):
            return min(tooth_h, 0.42 * min(yl(a) - yu(a), yl(b) - yu(b)))

        pts = []

        def walk(x0, x1, teeth, yfn, down, joff):
            items = [(x0 + (x1 - x0) * i / 24, i, None) for i in range(25)]
            for tt in teeth:
                items += [(tt[0], -1, tt), (tt[1], -1, tt)]
            items.sort(key=lambda it: it[0] if x1 > x0 else -it[0])
            for x, i, tt in items:
                if tt is None:
                    if any(a - 1e-6 <= x <= b + 1e-6 for a, b in teeth):
                        continue
                    j = MOUTH_JIT[(i + joff) % 64] * 4 * env(x)
                    pts.append((cx + x * hw, cy + yfn(x) + j))
                else:
                    a, b = tt
                    h = th(a, b)
                    if h < 1.5:
                        continue
                    tip = max(yfn(a), yfn(b)) + h if down else min(yfn(a), yfn(b)) - h
                    entering = (x == a) if x1 > x0 else (x == b)
                    if entering:
                        pts.extend([(cx + x * hw, cy + yfn(x)), (cx + x * hw, cy + tip)])
                    else:
                        pts.extend([(cx + x * hw, cy + tip), (cx + x * hw, cy + yfn(x))])

        walk(-1.0, 1.0, UPPER_TEETH, yu, True, 0)
        walk(1.0, -1.0, LOWER_TEETH, yl, False, 31)
        return pts

    # ------------------------------------------------------------ render ---
    def render(self, t):
        P = dict(self.cur)
        trig, k, tx = self.trigger_k(t)
        bob = tilt = shake = 0.0
        trig_open = 0.0
        if trig == "laugh":
            blend(P, LAUGH_POSE, k)
            ha = 0.5 + 0.5 * math.sin(tx * 2 * math.pi * 5.2 - math.pi / 2)
            trig_open = k * (0.3 + 0.55 * ha)
            bob = k * (ha * 10 - 5)
            tilt = k * 0.035 * math.sin(tx * 2 * math.pi * 1.1)
            P["bright"] *= 1 + 0.2 * k * ha
        elif trig == "scream":
            blend(P, SCREAM_POSE, k)
            trig_open = k * (0.92 + 0.08 * math.sin(tx * 40))
            shake = 9 * k
            P["bright"] *= 1 + 0.15 * math.sin(tx * 31) * k
        elif trig == "startle":
            blend(P, STARTLE_POSE, k)
            trig_open = k * 0.7
            bob = -16 * k
            shake = 6 * k

        P["eye_open"] *= 1.0 if (trig in ("scream", "startle") and k > 0.3) else self.blink_open(t)
        if t - self.micro["start"] < 0.7:
            m = 0.25 * math.sin(math.pi * (t - self.micro["start"]) / 0.7)
            P["skew"] += m
            P["smile"] += m * 0.3
        elif self.eff_mood == "idle" and t > self.micro["next"]:
            self.micro["start"], self.micro["next"] = t, t + random.uniform(7, 15)

        # speech: amplitude opens the jaw, visemes shape it
        talk = clamp(self.env ** 0.75 * self.speak_gain)
        vc = self.vis_cur
        if self.vis_live and talk < 0.02:
            talk = vc["open"] * 0.75  # visemes without amplitude still animate
        else:
            talk *= lerp(1.0, vc["open"], 0.6)
        mouth_open = max(lerp(P["mouth_open"], 0.92, talk * 0.9), trig_open)
        mo = dict(open=clamp(mouth_open, 0, 1.05), width=P["mouth_width"] * vc["width"],
                  round=vc["round"] if self.vis_live else P["round"],
                  teeth=vc["teeth"] if self.vis_live else P["teeth"])
        P["bright"] *= 1 + talk * 0.22

        light = P["bright"] * self.fl["v"]
        sx = sy = 0.0
        if P["tremble"] > 0.01:
            sx += (random.random() - 0.5) * 3 * P["tremble"]
            sy += (random.random() - 0.5) * 3 * P["tremble"]
        if shake:
            sx += (random.random() - 0.5) * 2 * shake
            sy += (random.random() - 0.5) * 2 * shake
        breath = 1 + 0.006 * math.sin(t * 2 * math.pi * 0.22)

        W, H, SC = self.W, self.H, self.SC
        s = SC * breath
        c, sn = math.cos(tilt), math.sin(tilt)
        ox, oy = W / 2 + sx * SC, H / 2 + (sy + bob) * SC

        def scr(pts):
            return [(ox + (x * c - y * sn) * s, oy + (x * sn + y * c) * s) for x, y in pts]

        gx, gy = self.gaze["x"], self.gaze["y"]
        polys = [scr(self.eye_poly(P, -1, gx, gy)), scr(self.eye_poly(P, 1, gx, gy)),
                 scr(self.mouth_poly(P, mo, gx, gy))]
        if not self.args.no_nose:
            polys.append(scr(self.nose_poly(P, gx)))
        polys = [p for p in polys if len(p) >= 3]

        # colors
        col = [P["r"], P["g"], P["b"]]
        inner_col = [int(clamp(v, 0, 255)) for v in shade(col, light)]
        rim_col = [int(clamp(v, 0, 255)) for v in
                   shade([lerp(col[i], (255, 215, 150)[i], 0.45) for i in range(3)], 0.8 * light)]

        # ---- skin (dim ribbed pumpkin lit from inside; drawn with the glow pass)
        self.screen.fill((0, 0, 0))
        skin = self.skin.copy()
        kk = clamp(light / 1.2, 0, 1.6)
        skin.fill([int(clamp(ch * kk, 0, 255)) for ch in col], special_flags=pygame.BLEND_RGB_MULT)

        # ---- carved features. Interior is the shape shifted down a few px, so
        # the uncovered sliver reads as the cut pumpkin wall (the "rim").
        self.feat.fill((0, 0, 0))
        if polys:
            rdx, rdy = -gx * 5 * SC, 7 * SC
            allx = [x for p in polys for x, _ in p]
            ally = [y for p in polys for _, y in p]
            x0, x1 = max(0, int(min(allx)) - 2), min(W, int(max(allx) + abs(rdx)) + 3)
            y0, y1 = max(0, int(min(ally)) - 2), min(H, int(max(ally) + rdy) + 3)
            if x1 > x0 and y1 > y0:
                box = pygame.Rect(x0, y0, x1 - x0, y1 - y0)
                for p in polys:
                    pygame.draw.polygon(self.feat, rim_col, p)
                for p in polys:
                    pygame.draw.polygon(self.feat, inner_col, [(x + rdx, y + rdy) for x, y in p])
                lx = W / 2 + (gx * 55 + self.fl["wx"]) * SC
                ly = H / 2 + (30 + self.fl["wy"]) * SC
                src = box.move(int(clamp(W - lx, 0, W)), int(clamp(H - ly, 0, H)))
                hs = self.hotspot.subsurface(src).copy()
                hk = int(clamp(255 * min(light, 1.4) / 1.4, 0, 255))
                hs.fill((hk, hk, hk), special_flags=pygame.BLEND_RGB_MULT)
                self.feat.blit(hs, box, special_flags=pygame.BLEND_RGB_ADD)
                self.feat.blit(self.falloff, box, area=src, special_flags=pygame.BLEND_RGB_MULT)
                # clip the shifted interior back to the real shape
                self.mask.fill((0, 0, 0), box)
                for p in polys:
                    pygame.draw.polygon(self.mask, (255, 255, 255), p)
                self.feat.blit(self.mask, box, area=box, special_flags=pygame.BLEND_RGB_MULT)
        self.screen.blit(self.feat, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

        # ---- glow + skin: blur by downscale, then one upscale for both
        if self.fx == "high":
            small = pygame.transform.smoothscale(self.feat, self.small_size)
            tiny = pygame.transform.smoothscale(small, (max(4, W // 24), max(4, H // 24)))
            small.fill((95, 95, 95), special_flags=pygame.BLEND_RGB_MULT)
            tiny.fill((120, 120, 120), special_flags=pygame.BLEND_RGB_MULT)
            small.blit(pygame.transform.smoothscale(tiny, self.small_size), (0, 0), special_flags=pygame.BLEND_RGB_ADD)
            small.blit(skin, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        else:
            small = skin
        self.screen.blit(pygame.transform.smoothscale(small, (W, H)), (0, 0), special_flags=pygame.BLEND_RGB_ADD)

        if self.show_hud:
            self._draw_hud(t)

    def _draw_hud(self, t):
        if self.font is None:
            pygame.font.init()
            self.font = pygame.font.Font(None, 22)
        lines = [f"fps {self.fps_est:4.1f}", f"mood {self.mood}{' (asleep)' if self.asleep else ''}",
                 f"state {self.state}", f"trig {self.trig_name or '-'}", f"talk {self.env:.2f}",
                 f"delay {self.amp_delay * 1000:.0f}ms", f"udp :{self.args.port}"]
        for i, line in enumerate(lines):
            self.screen.blit(self.font.render(line, True, (255, 200, 140)), (10, 8 + i * 18))

    # -------------------------------------------------------------- main ---
    def on_key(self, key, t):
        if key in (pygame.K_ESCAPE,):
            return False
        nums = [pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5, pygame.K_6, pygame.K_7]
        if key in nums:
            self.demo = False
            self.set_mood(MOOD_KEYS[nums.index(key)], None, t)
        elif key == pygame.K_l:
            self.trigger("laugh", None, t)
        elif key == pygame.K_s:
            self.trigger("scream", None, t)
        elif key == pygame.K_t:
            self.trigger("startle", None, t)
        elif key == pygame.K_SPACE:
            self.fake.start(2.5, t)
        elif key == pygame.K_q:
            self.set_state("idle", t)
        elif key == pygame.K_w:
            self.set_state("listening", t)
        elif key == pygame.K_e:
            self.set_state("thinking", t)
        elif key == pygame.K_h:
            self.show_hud = not self.show_hud
        elif key == pygame.K_d:
            self.demo = not self.demo
            self.demo_next = 0
        return True

    def run(self):
        clock = pygame.time.Clock()
        last = time.monotonic()
        running = True
        while running:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    running = self.on_key(ev.key, time.monotonic())
            t = time.monotonic()
            dt = min(0.1, t - last)
            last = t
            self.update(t, dt)
            self.render(t)
            pygame.display.flip()
            self.frames += 1
            if t - self.fps_t >= 1.0:
                self.fps_est = self.frames / (t - self.fps_t)
                self.frames, self.fps_t = 0, t
            clock.tick(self.args.fps)
        pygame.quit()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Procedural jack-o'-lantern face")
    ap.add_argument("--template", default="pumpkin", help="face look in templates/<name>.json")
    ap.add_argument("--windowed", action="store_true", help="window instead of fullscreen")
    ap.add_argument("--size", type=lambda s: tuple(int(v) for v in s.lower().split("x")),
                    help="resolution, e.g. 800x480 (default: native)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--host", default="127.0.0.1", help="UDP bind address (0.0.0.0 to drive from another machine)")
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--fx", choices=["high", "low"], default="high", help="low disables glow")
    ap.add_argument("--amp-delay-ms", type=float, default=0.0, help="shift mouth later (+) or earlier (-) vs audio")
    ap.add_argument("--speak-gain", type=float, default=1.15)
    ap.add_argument("--mood-timeout", type=float, default=20.0, help="seconds before a mood returns to idle (0 = hold)")
    ap.add_argument("--sleep-after", type=float, default=120.0, help="seconds of inactivity before sleepy (0 = never)")
    ap.add_argument("--no-nose", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--hud", action="store_true")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    load_template(args.template)
    face = Face(args)
    face.default_mood = "sinister" if "sinister" in MOODS else face.default_mood
    face.run()


if __name__ == "__main__":
    main()
