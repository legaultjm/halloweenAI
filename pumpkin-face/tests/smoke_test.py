#!/usr/bin/env python3
"""
Acceptance checks from SPEC.md. Runs headless; safe to run while the real face
is up (uses its own port).

    python3 tests/smoke_test.py
"""
import os
import resource
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

import pumpkin_face as pf  # noqa: E402
from face_client import FaceClient, MoodTagParser, _babble, levels, strip_tags  # noqa: E402

PORT = 5199
RSS_LIMIT_MB = 120       # SPEC: steady-state RSS budget
GROWTH_LIMIT_MB = 5      # SPEC: no growth under sustained load
FRAME_MS_LIMIT = 33.0    # SPEC: must sustain 30 fps on this machine


def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}")
    if not cond:
        check.failed = True


check.failed = False


def main():
    # ---- parser
    p, out = MoodTagParser(), []
    a, b = "[mood:sinister] Ohh [laugh]hi [mo", "od:angry]grr [array] [mood:bogus]x"
    for ch in (a[:3], a[3:12], a[12:], b[:5], b[5:]):
        out += p.feed(ch)
    out += p.flush()
    text = "".join(v for k, v in out if k == "text")
    events = [v for k, v in out if k == "event"]
    check("parser: tags split across chunks", events == [
        {"type": "mood", "name": "sinister"}, {"type": "trigger", "name": "laugh"},
        {"type": "mood", "name": "angry"}], str(events))
    check("parser: tags removed, normal brackets kept", "mood" not in text and "[array]" in text, repr(text))
    check("parser: strip_tags", strip_tags("[mood:happy] Hi [laugh] there") == "Hi there")

    lv = levels(_babble(1.0), 22050, 60)
    check("levels: 60/s in 0..1", len(lv) == 60 and lv.min() >= 0 and lv.max() <= 1 and lv.max() > 0.5)
    check("levels: silence is closed", levels(np.zeros(22050, np.int16), 22050).max() == 0)

    # ---- live face over UDP
    face = pf.Face(pf.parse_args(["--windowed", "--size", "800x480", "--port", str(PORT), "--sleep-after", "0"]))
    c = FaceClient(port=PORT)

    def pump(sec):
        t0 = last = time.monotonic()
        while time.monotonic() - t0 < sec:
            t = time.monotonic()
            face.update(t, t - last)
            last = t
            face.render(t)
            time.sleep(0.005)

    c.mood("angry"); pump(0.1)
    check("mood over UDP", face.mood == "angry")
    c.mood("devious"); pump(0.1)
    check("mood alias devious->sinister", face.mood == "sinister")
    c.send({"type": "mood", "name": "listening"}); pump(0.1)
    check("state sent as mood name", face.state == "listening" and face.mood == "sinister")
    c.mood("idle"); pump(0.1)
    check("idle mood", face.mood == "idle")
    for trig in ("laugh", "scream", "startle"):
        c.trigger(trig); pump(0.1)
        check(f"trigger {trig}", face.trig_name == trig)
    c.mood("sad", hold=0.3); pump(0.6)
    check("mood hold returns to idle", face.mood == "idle")
    c.viseme("oo"); pump(0.05)
    check("viseme alias oo->round", face.vis_live and face.vis["width"] == 0.58)
    c.send("garbage"); c.sock.sendto(b"{not json", c.addr); pump(0.05)
    check("bad messages ignored", True)

    # ---- timing: mouth opens when scheduled, not before, and closes after
    face.trig_name = None
    start = time.monotonic() + 0.4
    c.send({"type": "env", "fps": 60, "t": start, "values": [1.0] * 30 + [0.0]})
    pump(0.3); early = face.env
    pump(0.25); during = face.env
    pump(0.8); after = face.env
    check("lip sync honours timestamps", early < 0.05 and during > 0.6 and after < 0.05,
          f"before={early:.2f} during={during:.2f} after={after:.2f}")

    # ---- memory: steady state and no growth under a flood of messages
    pump(1.0)
    base = rss_mb()
    check(f"steady RSS <= {RSS_LIMIT_MB} MB", base <= RSS_LIMIT_MB, f"{base:.1f} MB")
    t_end = time.monotonic() + 6
    while time.monotonic() < t_end:
        now = time.monotonic()
        c.send({"type": "env", "fps": 86, "t": now, "values": [0.5] * 240})
        c.send({"type": "env", "fps": 86, "t": now + 3600, "values": [0.5] * 240})  # far future: must be dropped
        c.mood(("angry", "happy", "sinister")[int(now * 3) % 3])
        pump(0.02)
    grown = rss_mb() - base
    check(f"RSS growth under flood <= {GROWTH_LIMIT_MB} MB", grown <= GROWTH_LIMIT_MB, f"+{grown:.1f} MB")
    check("speech queue bounded", len(face.amp_q) <= pf.MAX_QUEUE, f"{len(face.amp_q)} items")

    # ---- frame cost
    t0 = time.perf_counter()
    for _ in range(90):
        t = time.monotonic()
        face.last_amp, face.last_amp_at = 0.6, t
        face.update(t, 1 / 30)
        face.render(t)
    ms = (time.perf_counter() - t0) / 90 * 1000
    check(f"frame cost <= {FRAME_MS_LIMIT} ms", ms <= FRAME_MS_LIMIT, f"{ms:.1f} ms/frame")

    print("\nALL PASSED" if not check.failed else "\nFAILURES ABOVE")
    sys.exit(1 if check.failed else 0)


if __name__ == "__main__":
    main()
