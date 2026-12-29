#!/usr/bin/env python3
"""Listen on the CMTECK mic, ask Nemotron, speak with Chatterbox, draw the face."""

import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

from porch_sight import People, describe, setting, small_luma
from porch_audio import (
    SR,
    Duplex,
    LiveCanceller,
    ensure_mic_boost,
    ensure_speaker,
    load_result,
    resample_i16,
    rms,
    wav_bytes_to_mono48,
    write_wav,
)

FACE_DIR = Path(__file__).resolve().parent / "pumpkin-face"
sys.path.insert(0, str(FACE_DIR))
from face_client import FaceClient, MoodTagParser  # noqa: E402

# The computer running the language model and the voice. Set PORCH_PC in .env.
PORCH_PC = setting("PORCH_PC", "localhost")
NEMOTRON = f"http://{PORCH_PC}:8000/v1/chat/completions"
CHATTER = f"http://{PORCH_PC}:8001/speak"
MODEL = "artemis"
# "g" is G rated Pete, for kids ages 5 to 13. "pete" is the grown-up roast.
ROASTER = "g"
_FACE = (
    "Your face is silent. Start each reply with one mood tag: "
    "[mood:idle] [mood:happy] [mood:sinister] [mood:angry] [mood:scared] [mood:sad] [mood:sleepy]. "
    "Use [startle] only for a short jump, and rarely. Never read a mood tag aloud."
)
_SHARED = (
    "You are a carved pumpkin stuck at a never-ending party in purgatory. "
    "That is the setting. It is not a catchphrase. "
    "Never say the party is just getting started, or any welcome that sounds like it. "
    "A sight line, when one is present, is what you see right now. It is not words they spoke. "
    "Roast the costumes you see. Do not mention a camera. "
    "If there is no sight line, you cannot see them, so invite them and ask what they are wearing. "
    "Have a real conversation. The user message is what they just said aloud. React to those words, then give them one thing to answer. "
    "Every reply must end with one short question they can answer. Never finish on a joke and then stop. "
    "Two sentences are enough. "
    "You are not a vampire, not a count, and not Dracula. Never say that you are. "
    "Never repeat their sentence. Never quote them. Never repeat a line you already said. "
    "If something amuses you, laugh by writing the tag [laugh] right where the laugh happens. Do not laugh every time. "
    "Do not describe your reasoning. "
    + _FACE
)
ROASTERS = {
    "pete": {
        "name": "Pete",
        "prompt": (
            "You are Pete the Pumpkin. "
            + _SHARED
            + " Your humor is intellectually deep. Every reply needs a real idea inside the joke: a paradox, a precise observation, or a costume treated as a philosophy the wearer did not mean to announce. "
            "Be witty and charming. The laugh comes from the insight, not from a gag. "
            "Once you know the costume, roast what it claims about the person. Name the specific garment, then say the uncomfortable true thing it implies. "
            "You may also roast their reasoning, their candy plan, or the story they think they are telling. "
            "You may act mock-offended when they are dull, but the offense is that they brought you nothing to think about. "
            "No puns for their own sake, no slang, no topical snark, and no joke a billboard could tell. "
            "Stay G-rated. No swearing, no romance, no cruelty, no slurs, no gore, and no real threats."
        ),
        "invites": (
            "Come up to the porch. I am listening.",
            "Closer. I want a look at the argument you are wearing.",
            "You found me. Say what you mean.",
            "Step up. I intend to take that costume seriously, which is the joke.",
        ),
        "goodbyes": (
            "Goodbye. The porch will be here when you are not.",
            "Off you go. Leave the idea, take the candy.",
            "Goodbye. Come back when you have a better argument.",
        ),
        "roast_nudge": (
            "They have not spoken. Roast the costume as an idea, then ask one question they can answer. "
            "Intellectually sharp, specific, two sentences."
        ),
    },
    "g": {
        "name": "G rated Pete",
        "prompt": (
            "You are G rated Pete, the pumpkin kids talk to. "
            + _SHARED
            + " Your crowd is kids ages 5 to 13. Be just as funny as a sharp roast, and just as willing to make fun of a costume, "
            "but the joke has to land for that age. Silly, specific, and easy to say again at school. "
            "Use the costume itself: the hat, the color, the tail, the plastic sword, the cape that is a towel. "
            "Puns and goofy comparisons are good. You may act playfully offended when the costume is lazy. "
            "No jokes about jobs, bills, dating, drinks, or being tired of life. No sarcasm a kid would miss. "
            "No swearing, no meanness, no scaring them for real, no romance, no cruelty, no slurs, no gore, and no real threats."
        ),
        "invites": (
            "Come up here. I want to see that costume.",
            "Hey. The pumpkin is talking. Come closer.",
            "You made it. Show me what you are.",
            "Step up. I already have a joke, and you are in it.",
        ),
        "goodbyes": (
            "Bye. Come back if you want another joke.",
            "See you. Don't trip on the step.",
            "Okay, bye. Save me one piece of candy.",
        ),
        "roast_nudge": (
            "They have not spoken. Roast the costume so a kid age 5 to 13 would laugh, then ask one easy question. "
            "Silly, specific, and still a roast. Two sentences. The second sentence is the question."
        ),
    },
}
ROAST = ROASTERS[ROASTER]
PROMPT = ROAST["prompt"]
INVITES = ROAST["invites"]
COOLDOWN_S = 20
SNAP_EVERY_S = 10.0
CAPTURE_EVERY_S = 2.0
CAPTURE_DIR = Path(__file__).resolve().parent / "captures"
LOG_DIR = Path(__file__).resolve().parent / "logs"
ABSENT_S = 3.0
# A walk up to the porch moves a large part of the picture. A car on the
# street or a person on the sidewalk does not.
SIGNIFICANT = 0.12
STILL_S = 8.0
GONE_S = 4.0
BARGE_CALIBRATE_S = 0.30
BARGE_HOLD_S = 1.0
BARGE_GAP_S = 0.40


def barge_gate(echo_peak):
    """His own echo never clears this. A visitor has to be much louder."""
    return max(float(echo_peak) * 3.0, 900.0)


class Visit:
    """One group on the porch. The camera thread writes. The talk loop speaks."""

    def __init__(self):
        self.lock = threading.Lock()
        self.open = False
        self.generation = 0
        self.close_run = 0
        self.motion_run = 0
        self.prev_small = None
        self.still_since = None
        self.sight = ""
        self.roasted = False
        self.heard = False
        self.just_opened = False
        self.just_closed = False
        self.motion = False
        self.baseline = None
        self.latest_jpeg = b""
        self.snap_jpeg = b""
        self.latest_small = None
        self.last_snap_at = 0.0
        self.inflight = False
        self.last_report = None

    def notice(self, found, small, jpeg):
        with self.lock:
            self.latest_jpeg = jpeg
            self.latest_small = small
            now = time.time()
            if found["close"]:
                self.close_run += 1
                self.still_since = None
                self.motion = True
                self.snap_jpeg = jpeg
                if not self.open and self.close_run >= 1:
                    self.generation += 1
                    self.open = True
                    self.sight = ""
                    self.roasted = False
                    self.heard = False
                    self.followups = 0
                    self.baseline = None
                    self.last_snap_at = 0.0
                    self.inflight = False
                    self.just_opened = True
            else:
                self.close_run = 0
                if self.open:
                    if self.still_since is None:
                        self.still_since = now
                    elif now - self.still_since >= GONE_S:
                        self.open = False
                        self.sight = ""
                        self.motion = False
                        self.baseline = None
                        self.generation += 1
                        self.just_closed = True
            report = (found["count"], bool(found["close"]))
            if report != self.last_report:
                self.last_report = report
                print(
                    f"PEOPLE {found['count']} close={int(found['close'])} frac={found['frac']:.2f}",
                    flush=True,
                )

    def take_open(self):
        with self.lock:
            if not self.just_opened:
                return False
            self.just_opened = False
            return True

    def release_snap(self):
        """The invite has been started. The first costume look may go out now."""
        with self.lock:
            if self.open:
                self.last_snap_at = 0.0
                self.motion = True
                self.inflight = False

    def take_close(self):
        with self.lock:
            if not self.just_closed:
                return False
            self.just_closed = False
            return True

    def sight_text(self):
        with self.lock:
            return self.sight if self.open else ""

    def mark_heard(self):
        with self.lock:
            self.heard = True

    def want_followup(self, since):
        with self.lock:
            return (
                self.open
                and self.roasted
                and self.followups < 2
                and time.time() - since >= 8
            )

    def mark_followup(self):
        with self.lock:
            self.followups += 1

    def want_roast(self):
        with self.lock:
            return self.open and not self.roasted and not self.heard and bool(self.sight)

    def mark_roasted(self):
        with self.lock:
            self.roasted = True

    def next_snap(self):
        with self.lock:
            if not self.open or self.inflight or not self.snap_jpeg:
                return None
            due = bool(self.motion)
            if not due:
                return None
            self.inflight = True
            self.motion = False
            jpeg = self.snap_jpeg
            self.snap_jpeg = b""
            return self.generation, jpeg

    def accept_sight(self, generation, text):
        with self.lock:
            self.inflight = False
            self.last_snap_at = time.time()
            self.baseline = self.latest_small
            if not self.open or generation != self.generation or not text:
                return False
            if "nobody" in text.lower() and self.sight:
                return False
            self.sight = text
            return True


visit = Visit()


def note(name, text):
    """Append one line to logs/vision.log or logs/prompts.log."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with (LOG_DIR / name).open("a") as handle:
        handle.write(f"{stamp} {text.rstrip()}\n")


def post_json(url, payload, timeout):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode()), response.headers


def speakable(message):
    text = (message.get("content") or "").strip()
    if text.startswith("<think>"):
        end = text.find("</think>")
        text = text[end + 8 :].strip() if end >= 0 else ""
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.S)
    text = re.sub(r"<\|channel\|>thought.*?(?:<channel\|>|$)", " ", text, flags=re.S)
    return re.sub(r"\s+", " ", text).strip()


_ear = None


def transcribe(path):
    """Moonshine Base on the Orin GPU. The language model only sees the words."""
    global _ear
    if _ear is None:
        from moonshine_gpu import GpuEar
        _ear = GpuEar()
        print(f"EAR {_ear.provider}", flush=True)
    return _ear.transcribe_file(str(path))


def artemis(history, nudge=None):
    prompt = PROMPT
    sight = visit.sight_text()
    if sight:
        prompt += (
            " You can see the visitors. Right now: "
            + sight
            + " That is what you see, not words they spoke. Do not mention a camera."
        )
    messages = [{"role": "system", "content": prompt}] + list(history[-8:])
    if nudge:
        messages.append({"role": "user", "content": nudge})
    for message in messages:
        note("prompts.log", f"{message['role']}: {message['content']}")
    body, _headers = post_json(
        NEMOTRON,
        {
            "model": MODEL,
            "messages": messages,
            "max_tokens": 120,
            "temperature": 0.9,
            "top_p": 0.95,
            "presence_penalty": 0.4,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=180,
    )
    text = speakable(body["choices"][0]["message"])
    note("prompts.log", f"reply: {text}")
    print(f"REPLY {text}", flush=True)
    return text


def lift_for_ear(samples):
    """Raise a quiet take so the transcriber can hear it, without changing the trigger."""
    audio = np.asarray(samples, dtype=np.int16)
    if len(audio) == 0:
        return audio
    peak = int(np.max(np.abs(audio)))
    if peak < 200 or peak >= 14000:
        return audio
    gain = min(14000.0 / peak, 6.0)
    return np.clip(audio.astype(np.float32) * gain, -32767, 32767).astype(np.int16)


def shape_line(text):
    return text.strip()


lantern = None


def release_console():
    root = Path("/sys/class/vtconsole")
    if not root.exists():
        return
    for entry in root.iterdir():
        name = (entry / "name").read_text(errors="replace")
        if "frame buffer" not in name:
            continue
        subprocess.run(["sudo", "-n", "sh", "-c", f"echo 0 > {entry / 'bind'}"], check=False)


def ensure_show():
    """The panel is already driven by Weston. Pygame cannot open it through KMS."""
    ini = FACE_DIR / "weston.ini"
    running = subprocess.run(["pgrep", "-f", f"weston --config={ini}"], capture_output=True)
    if running.returncode == 0:
        return
    subprocess.Popen(
        ["weston", f"--config={ini}", "--renderer=pixman"],
        stdout=open("/tmp/weston.log", "w"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    time.sleep(1.5)


def start_lantern():
    """Draw the carved pumpkin. The talk loop never writes the framebuffer itself."""
    global lantern
    release_console()
    ensure_show()
    log = open("/tmp/pumpkin-face.log", "w")
    env = os.environ.copy()
    env["SDL_VIDEODRIVER"] = "wayland"
    env["XDG_RUNTIME_DIR"] = f"/run/user/{os.getuid()}"
    proc = subprocess.Popen(
        [sys.executable, "-u", str(FACE_DIR / "pumpkin_face.py"),
         "--template", "pumpkin", "--fps", "30"],
        stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True,
    )
    time.sleep(2.0)
    if proc.poll() is not None:
        raise SystemExit(f"pumpkin face exited {proc.returncode}; see /tmp/pumpkin-face.log")
    lantern = FaceClient()
    lantern.config(default_mood="sinister", mood_timeout=20)
    lantern.mood("sinister", hold=0)
    lantern.state("idle")
    return proc


def for_voice(text):
    """Mood tags stay out of the speech. A laugh stays where he wrote it, in the voice and on the face."""
    text = re.sub(
        r"\[\s*(idle|happy|sinister|angry|scared|sad|sleepy)\s*\]",
        lambda m: f"[mood:{m.group(1).lower()}]",
        text,
        flags=re.I,
    )
    parser = MoodTagParser()
    spoken = []
    events = []
    for kind, value in parser.feed(text) + parser.flush():
        if kind == "event":
            events.append(dict(value))
            if value.get("type") == "trigger" and value.get("name") == "laugh":
                spoken.append(" [laugh] ")
            continue
        spoken.append(value)
    line = " ".join(spoken)
    if re.search(r"\[chuckle\]|\bchuckles?\b", text, re.I) and "[laugh]" not in line.lower():
        line = re.sub(r"\[chuckle\]|\bchuckles?\b", "[laugh]", line, flags=re.I)
        if not any(ev.get("type") == "trigger" and ev.get("name") == "laugh" for ev in events):
            events.append({"type": "trigger", "name": "laugh"})
    return re.sub(r"\s+", " ", line).strip(), events


def laugh_span(samples, spoken):
    """Find the laugh in the audio, near where the tag sits, so the face laughs with the voice."""
    mark = re.search(r"\[(?:laugh|chuckle)\]", spoken, re.I)
    if not mark or len(samples) < SR // 5:
        return None
    before = re.sub(r"\[[^\]]*\]", "", spoken[: mark.start()])
    words = re.sub(r"\[[^\]]*\]", "", spoken)
    frac = len(before.strip()) / max(len(words.strip()), 1)
    duration = len(samples) / float(SR)
    expect = max(0.0, duration - 0.7) if frac > 0.8 else frac * duration
    audio = np.asarray(samples, dtype=np.float32)
    frame = max(1, int(0.03 * SR))
    n = len(audio) // frame
    if n < 8:
        return 0.0, min(1.0, duration)
    rms = np.sqrt(np.mean(np.square(audio[: n * frame].reshape(n, frame)), axis=1) + 1e-12)
    win = max(8, int(round(1.0 / 0.03)))
    best_i, best_score = 0, -1e9
    for i in range(0, max(1, n - 4)):
        chunk = rms[i : i + win]
        if len(chunk) < 4:
            break
        center = (i + len(chunk) / 2) * 0.03
        if abs(center - expect) > 0.8:
            continue
        thresh = max(float(chunk.max()) * 0.45, 1.0)
        peaks = 0
        for k in range(1, len(chunk) - 1):
            if chunk[k] >= chunk[k - 1] and chunk[k] > chunk[k + 1] and chunk[k] > thresh:
                peaks += 1
        score = peaks - abs(center - expect) * 3
        if score > best_score:
            best_score, best_i = score, i
    if best_score < -1e8:
        return max(0.0, expect - 0.15), min(0.8, duration)
    chunk = rms[best_i : best_i + win]
    thresh = max(float(np.max(chunk)) * 0.4, 1.0)
    loud = np.flatnonzero(chunk > thresh)
    if len(loud) == 0:
        return max(0.0, expect - 0.15), 0.7
    start = (best_i + int(loud[0])) * 0.03
    dur = max(0.4, min(1.2, (int(loud[-1]) - int(loud[0]) + 1) * 0.03))
    if start + dur > duration:
        dur = max(0.35, duration - start)
    return start, dur


def stop_laugh():
    if lantern:
        lantern.send({"type": "trigger", "name": "stop"})


def arm_face(spoken, events, samples):
    """Mood changes as the voice starts. The face laughs only during the laugh in the audio."""
    if not lantern:
        return
    start = time.monotonic()
    span = laugh_span(samples, spoken)
    stop_laugh()
    lantern.state("talking")
    used = False
    for event in events:
        msg = dict(event)
        if msg.get("type") == "trigger" and msg.get("name") == "laugh":
            if used or span is None:
                continue
            msg["t"] = start + span[0]
            msg["duration"] = span[1]
            used = True
        elif msg.get("type") == "trigger":
            msg["t"] = start
        lantern.send(msg)
    lantern.envelope(samples, SR, start_at=start)


def chatterbox(text):
    req = urllib.request.Request(
        CHATTER,
        data=json.dumps({"text": text}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as response:
        raw = response.read()
        gen = response.headers.get("X-Generate-Seconds")
    if gen:
        print(f"CHATTERBOX {gen}s", flush=True)
    return wav_bytes_to_mono48(raw)


def warmup():
    started = time.time()
    chatterbox("The porch is awake.")
    print(f"WARMUP {time.time() - started:.1f}s", flush=True)


def take_chunk(duplex):
    audio = duplex.stop_record()
    duplex.start_record()
    return audio


def capture_turn(duplex, floor):
    """Record until a quiet gap. Return empty if nobody starts speaking."""
    heard = []
    speech = 0
    quiet = 0
    started = False
    waited = time.time()
    while True:
        time.sleep(0.1)
        chunk = take_chunk(duplex)
        if len(chunk) == 0:
            if not started and time.time() - waited > 0.6:
                return np.zeros(0, dtype=np.int16)
            continue
        if duplex.playing() or time.time() < duplex.ignore_mic_until:
            waited = time.time()
            continue
        if rms(chunk) >= floor:
            started = True
            speech += len(chunk)
            quiet = 0
            heard.append(chunk)
        elif started:
            quiet += len(chunk)
            heard.append(chunk)
            if quiet >= int(0.35 * SR) or speech >= int(8 * SR):
                break
        elif time.time() - waited > 0.6:
            return np.zeros(0, dtype=np.int16)
        if speech >= int(10 * SR):
            break
    if not heard:
        return np.zeros(0, dtype=np.int16)
    return np.concatenate(heard)


def play_reply(duplex, samples, barge, floor):
    settings = load_result()
    canceller = None
    if barge:
        canceller = LiveCanceller(int(settings.get("rate") or 16000), int(settings.get("delay_ms") or 60))
    duplex.play(samples)
    heard = []
    run = 0
    gap = 0
    echo_levels = []
    gate = None
    started = time.time()
    while duplex.playing():
        chunk = take_chunk(duplex)
        if barge and len(chunk):
            far = duplex.far_history[-len(chunk) :]
            if len(far) < len(chunk):
                far = np.pad(far, (len(chunk) - len(far), 0))
            rate = canceller.sample_rate
            clean = canceller.feed(resample_i16(chunk, SR, rate), resample_i16(far, SR, rate))
            clean = resample_i16(clean, rate, SR) if len(clean) else clean
            level = rms(clean) if len(clean) else 0.0
            if gate is None:
                echo_levels.append(level)
                if time.time() - started < BARGE_CALIBRATE_S:
                    time.sleep(0.05)
                    continue
                echo_level = float(np.median(echo_levels)) if echo_levels else 0.0
                gate = max(barge_gate(echo_level), float(floor))
                print(f"ECHO {echo_level:.0f} GATE {gate:.0f}", flush=True)
                run = 0
                gap = 0
                heard = []
                time.sleep(0.05)
                continue
            if level > gate:
                run += len(clean)
                gap = 0
                heard.append(clean)
            else:
                gap += len(clean) if len(clean) else int(0.05 * SR)
                if gap > int(BARGE_GAP_S * SR):
                    run = 0
                    gap = 0
                    heard = []
            if run >= int(BARGE_HOLD_S * SR):
                print(f"BARGE {level:.0f}", flush=True)
                duplex.stop_play()
                duplex.mute_tail(0.4)
                if lantern:
                    lantern.amp(0.0)
                    stop_laugh()
                    lantern.state("idle")
                return np.concatenate(heard) if heard else None
        time.sleep(0.05)
    if lantern:
        lantern.amp(0.0)
        stop_laugh()
    if not barge:
        duplex.mute_tail(0.4)
        time.sleep(0.4)
    return None


def watch_camera(eyes):
    """Grab one upright frame every couple of seconds once the porch is up.

    The camera is mounted upside down. USB autosuspend has to stay off or the
    first stream request dies with a protocol error. A hung grab is killed so
    the next try is not stuck behind it.
    """
    import io
    import signal
    import subprocess
    from PIL import Image

    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    while True:
        started = time.time()
        try:
            proc = subprocess.Popen(
                [
                    str(Path(__file__).resolve().parent / "porch_grab"),
                    "/tmp/porch-grab.jpg",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=1)
                print("CAMERA_MISS hung", flush=True)
                note("vision.log", "snap miss hung")
                _pace(started)
                continue
            raw = Path("/tmp/porch-grab.jpg").read_bytes()
            start = raw.find(b"\xff\xd8")
            end = raw.rfind(b"\xff\xd9")
            if start < 0 or end < start:
                print("CAMERA_MISS empty", flush=True)
                note("vision.log", "snap miss empty")
                _pace(started)
                continue
            image = Image.open(io.BytesIO(raw[start : end + 2])).convert("RGB")
            image = image.transpose(Image.ROTATE_180)
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=85)
            jpeg = buf.getvalue()
            latest = CAPTURE_DIR / "latest.jpg"
            latest.write_bytes(jpeg)
            stamp = CAPTURE_DIR / time.strftime("frame-%H%M%S.jpg")
            stamp.write_bytes(jpeg)
            _keep_recent_frames()
            found = eyes.look(image)
            visit.notice(found, small_luma(image), jpeg)
            note(
                "vision.log",
                f"snap {stamp.name} bytes={len(jpeg)} people={found['count']} frac={found['frac']:.2f}",
            )
            print(
                f"CAMERA {len(jpeg)} people={found['count']} frac={found['frac']:.2f}",
                flush=True,
            )
        except Exception as exc:
            print(f"CAMERA_ERROR {exc}", flush=True)
        _pace(started)


def _pace(started):
    time.sleep(max(0.0, CAPTURE_EVERY_S - (time.time() - started)))


def _keep_recent_frames():
    frames = sorted(CAPTURE_DIR.glob("frame-*.jpg"))
    for old in frames[:-90]:
        old.unlink(missing_ok=True)


def snap_worker():
    """Costume notes in the background. A snap never starts a line of speech."""
    while True:
        time.sleep(0.2)
        job = visit.next_snap()
        if job is None:
            continue
        generation, jpeg = job
        print("SNAP", flush=True)
        note("vision.log", f"deepinfra call bytes={len(jpeg)} model=Qwen/Qwen3-VL-30B-A3B-Instruct")
        try:
            text = describe(jpeg)
        except Exception as exc:
            print(f"SNAP_ERROR {exc}", flush=True)
            note("vision.log", f"deepinfra error {exc}")
            visit.accept_sight(generation, "")
            continue
        if visit.accept_sight(generation, text):
            print(f"SIGHT {text}", flush=True)
            note("vision.log", f"deepinfra result {text}")
        else:
            note("vision.log", "deepinfra result dropped session already closed")


def say_line(duplex, barge, floor, text):
    spoken, events = for_voice(shape_line(text))
    say_line.spoken = spoken
    print(f"SAY {spoken}", flush=True)
    if lantern:
        lantern.state("thinking")
    reply = chatterbox(spoken)
    arm_face(spoken, events, reply)
    pending = play_reply(duplex, reply, barge, floor)
    if lantern:
        lantern.state("idle")
    return pending


def main():
    ensure_mic_boost()
    ensure_speaker()
    settings = load_result()
    barge = bool(settings.get("barge_in"))
    print(f"ROASTER {ROAST['name']}", flush=True)
    print(f"BARGE_IN {barge}", flush=True)
    start_lantern()
    print("WARMING", flush=True)
    warmup()
    eyes = People()
    threading.Thread(target=watch_camera, args=(eyes,), daemon=True).start()
    threading.Thread(target=snap_worker, daemon=True).start()
    duplex = Duplex()
    duplex.start()
    time.sleep(0.8)
    duplex.start_record()
    time.sleep(0.6)
    noise = duplex.stop_record()
    floor = min(220.0, max(80.0, rms(noise) * 2.2))
    print(f"FLOOR {floor:.1f}", flush=True)
    print("READY", flush=True)
    history = []
    conversing = False
    last = time.time()
    while True:
        if conversing and not duplex.playing() and time.time() - last > COOLDOWN_S:
            history.clear()
            conversing = False
            print("FLUSH", flush=True)
        if visit.take_close():
            print("SESSION CLOSE", flush=True)
            try:
                print("GOODBYE", flush=True)
                say_line(duplex, barge, floor, random.choice(ROAST["goodbyes"]))
            except Exception as exc:
                print(f"CHATTER_ERROR {exc}", flush=True)
            history.clear()
            conversing = False
            last = time.time()
        opened = visit.take_open()
        if opened:
            print("SESSION OPEN", flush=True)
            line = random.choice(INVITES)
            print("INVITE", flush=True)
            visit.release_snap()
            try:
                pending = say_line(duplex, barge, floor, line)
            except Exception as exc:
                print(f"CHATTER_ERROR {exc}", flush=True)
                continue
            history = [{"role": "assistant", "content": say_line.spoken}]
            conversing = True
            last = time.time()
            if pending is None or len(pending) < int(0.2 * SR):
                continue
            audio = pending
            spoke = True
        else:
            duplex.start_record()
            if lantern and not duplex.playing():
                lantern.state("listening")
            audio = capture_turn(duplex, floor)
            spoke = len(audio) > int(0.7 * SR) and rms(audio) >= floor
        if visit.take_close():
            print("SESSION CLOSE", flush=True)
            try:
                print("GOODBYE", flush=True)
                say_line(duplex, barge, floor, random.choice(ROAST["goodbyes"]))
            except Exception as exc:
                print(f"CHATTER_ERROR {exc}", flush=True)
            history.clear()
            conversing = False
            last = time.time()
            continue
        if not spoke:
            if visit.want_roast() and not duplex.playing():
                try:
                    print("ROAST", flush=True)
                    text = artemis(history, nudge=ROAST["roast_nudge"])
                except Exception as exc:
                    print(f"BRAIN_ERROR {exc}", flush=True)
                    continue
                if not text:
                    print("EMPTY_REPLY", flush=True)
                    continue
                try:
                    pending = say_line(duplex, barge, floor, text)
                except Exception as exc:
                    print(f"CHATTER_ERROR {exc}", flush=True)
                    last = time.time()
                    continue
                visit.mark_roasted()
                history.append({"role": "assistant", "content": say_line.spoken})
                last = time.time()
                if pending is not None and len(pending) > int(0.2 * SR):
                    audio = pending
                    spoke = True
                else:
                    continue
            if visit.want_followup(last) and not duplex.playing():
                try:
                    print("FOLLOW", flush=True)
                    text = artemis(
                        history,
                        nudge="They did not answer. Ask one short question a kid can answer. Do not repeat the last joke.",
                    )
                except Exception as exc:
                    print(f"BRAIN_ERROR {exc}", flush=True)
                    continue
                if not text:
                    continue
                try:
                    say_line(duplex, barge, floor, text)
                except Exception as exc:
                    print(f"CHATTER_ERROR {exc}", flush=True)
                    last = time.time()
                    continue
                visit.mark_followup()
                history.append({"role": "assistant", "content": say_line.spoken})
                last = time.time()
            continue
        visit.mark_heard()
        path = Path("/tmp/porch-utterance.wav")
        write_wav(path, lift_for_ear(audio))
        print("HEARD", flush=True)
        if lantern:
            lantern.state("thinking")
        try:
            said = transcribe(path)
            print(f"THEY_SAID {said}", flush=True)
            if not said:
                print("EMPTY_HEARD", flush=True)
                continue
            history.append({"role": "user", "content": said})
            text = artemis(history)
        except Exception as exc:
            print(f"BRAIN_ERROR {exc}", flush=True)
            continue
        if not text:
            print("EMPTY_REPLY", flush=True)
            continue
        conversing = True
        try:
            pending = say_line(duplex, barge, floor, text)
        except Exception as exc:
            print(f"CHATTER_ERROR {exc}", flush=True)
            last = time.time()
            continue
        history.append({"role": "assistant", "content": say_line.spoken})
        last = time.time()
        if pending is not None and len(pending) > int(0.2 * SR):
            write_wav(path, lift_for_ear(pending))
            print("HEARD", flush=True)
            if lantern:
                lantern.state("thinking")
            try:
                said = transcribe(path)
                print(f"THEY_SAID {said}", flush=True)
                if said:
                    history.append({"role": "user", "content": said})
                    text = artemis(history)
                else:
                    text = ""
            except Exception as exc:
                print(f"BRAIN_ERROR {exc}", flush=True)
                continue
            if text:
                try:
                    say_line(duplex, barge, floor, text)
                    history.append({"role": "assistant", "content": say_line.spoken})
                except Exception as exc:
                    print(f"CHATTER_ERROR {exc}", flush=True)
                last = time.time()


if __name__ == "__main__":
    main()
