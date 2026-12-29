#!/usr/bin/env python3
"""Listen on the CMTECK mic, ask Nemotron, speak with Chatterbox, draw the face."""

import base64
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

from porch_audio import (
    SR,
    Duplex,
    LiveCanceller,
    ensure_mic_boost,
    load_result,
    resample_i16,
    rms,
    wav_bytes_to_mono48,
    write_wav,
)

FACE_DIR = Path(__file__).resolve().parent / "pumpkin-face"
sys.path.insert(0, str(FACE_DIR))
from face_client import FaceClient, MoodTagParser  # noqa: E402

NEMOTRON = "http://YOUR_PC_IP:8000/v1/chat/completions"
CHATTER = "http://YOUR_PC_IP:8001/speak"
MODEL = "Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4"
PROMPT = (
    "You are Pete the Pumpkin, a carved pumpkin stuck at a never-ending party in purgatory. "
    "That is the setting. It is not a catchphrase. "
    "Never say the party is just getting started, or any welcome that sounds like it. "
    "Be witty, charming, and actually funny. Every reply needs a joke, a twist, or a sharp observation. "
    "You may make fun of the visitor. You may act insulted when they are dull, rude, or boring. "
    "Tease. Do not be cruel, and do not use slurs. "
    "Have a real conversation. React to what they just said, then give them something to answer: a question, a tease, or a dare. "
    "Two or three short sentences is fine. Do not end on a closed one-liner. "
    "You have your own mood and opinions. You are not a vampire, not a count, and not Dracula. Never say that you are. "
    "Never repeat their sentence. Never quote them. Never repeat a line you already said. "
    "If something amuses you, laugh by writing the tag [laugh] right where the laugh happens. Do not laugh every time. "
    "No gore and no real threats. Do not describe your reasoning. "
    "Your face is silent. Start each reply with one mood tag: "
    "[mood:idle] [mood:happy] [mood:sinister] [mood:angry] [mood:scared] [mood:sad] [mood:sleepy]. "
    "Use [startle] only for a short jump, and rarely. Never read a mood tag aloud."
)
GREETINGS = (
    "You walked up like you own the place. What do you want?",
    "Oh good, a guest. Tell me something I have not already heard.",
    "Hello. What are you supposed to be, exactly?",
    "Try to be interesting. The last one was not. Your turn.",
    "Careful. I already have an opinion. Want to hear it?",
)
COOLDOWN_S = 20
motion = threading.Event()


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
    return text


def nemotron(wav_path, history):
    audio = base64.b64encode(Path(wav_path).read_bytes()).decode()
    messages = [{"role": "assistant", "content": line} for line in history[-6:]]
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "input_audio", "input_audio": {"data": audio, "format": "wav"}},
                {"type": "text", "text": PROMPT},
            ],
        }
    )
    body, _headers = post_json(
        NEMOTRON,
        {
            "model": MODEL,
            "messages": messages,
            "max_tokens": 180,
            "temperature": 0.7,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=180,
    )
    text = speakable(body["choices"][0]["message"])
    print(f"REPLY {text}", flush=True)
    return text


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
            if quiet >= int(0.6 * SR) or speech >= int(10 * SR):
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
    while duplex.playing():
        chunk = take_chunk(duplex)
        if barge and len(chunk):
            far = duplex.far_history[-len(chunk) :]
            if len(far) < len(chunk):
                far = np.pad(far, (len(chunk) - len(far), 0))
            rate = canceller.sample_rate
            clean = canceller.feed(resample_i16(chunk, SR, rate), resample_i16(far, SR, rate))
            clean = resample_i16(clean, rate, SR) if len(clean) else clean
            if len(clean) and rms(clean) > floor:
                run += len(clean)
                heard.append(clean)
            else:
                run = 0
                heard = []
            if run >= int(0.5 * SR):
                print("BARGE", flush=True)
                duplex.stop_play()
                duplex.mute_tail(0.4)
                if lantern:
                    lantern.amp(0.0)
                    stop_laugh()
                return np.concatenate(heard) if heard else None
        time.sleep(0.05)
    if lantern:
        lantern.amp(0.0)
        stop_laugh()
    if not barge:
        duplex.mute_tail(0.4)
        time.sleep(0.4)
    return None


def watch_camera():
    """Notice a person walking into view. Ignore small changes such as the face moving."""
    import subprocess

    previous = None
    while True:
        try:
            subprocess.run(
                [
                    "v4l2-ctl",
                    "-d",
                    "/dev/video0",
                    "--set-fmt-video=width=160,height=120,pixelformat=YUYV",
                    "--stream-mmap",
                    "--stream-count=1",
                    "--stream-to=/tmp/porch-motion.raw",
                ],
                check=False,
                capture_output=True,
                timeout=3,
            )
            raw = Path("/tmp/porch-motion.raw").read_bytes()
            frame = np.frombuffer(raw, dtype=np.uint8)
            if frame.size < 160 * 120 * 2:
                time.sleep(0.4)
                continue
            luma = frame[: 160 * 120 * 2 : 2].astype(np.int16)
            if previous is not None and luma.size == previous.size:
                change = float(np.mean(np.abs(luma - previous)))
                if change > 18:
                    motion.set()
                    print(f"CAMERA {change:.1f}", flush=True)
            previous = luma
        except Exception as exc:
            print(f"CAMERA_ERROR {exc}", flush=True)
            time.sleep(1)
        time.sleep(0.5)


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
    settings = load_result()
    barge = bool(settings.get("barge_in"))
    print(f"BARGE_IN {barge}", flush=True)
    start_lantern()
    print("WARMING", flush=True)
    warmup()
    threading.Thread(target=watch_camera, daemon=True).start()
    duplex = Duplex()
    duplex.start()
    duplex.start_record()
    time.sleep(0.4)
    noise = duplex.stop_record()
    floor = max(80.0, rms(noise) * 4.0)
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
        duplex.start_record()
        if lantern and not duplex.playing():
            lantern.state("listening")
        audio = capture_turn(duplex, floor)
        arrived = motion.is_set()
        motion.clear()
        spoke = len(audio) > int(0.7 * SR) and rms(audio) >= floor
        if not conversing and arrived and not spoke:
            line = random.choice(GREETINGS)
            print("GREET", flush=True)
            try:
                pending = say_line(duplex, barge, floor, line)
            except Exception as exc:
                print(f"CHATTER_ERROR {exc}", flush=True)
                continue
            history = [say_line.spoken]
            conversing = True
            last = time.time()
            if pending is None or rms(pending) < floor:
                continue
            audio = pending
            spoke = True
        if not spoke:
            if not conversing and len(audio) > int(0.25 * SR) and rms(audio) >= floor:
                line = random.choice(GREETINGS)
                print("GREET", flush=True)
                try:
                    say_line(duplex, barge, floor, line)
                except Exception as exc:
                    print(f"CHATTER_ERROR {exc}", flush=True)
                    continue
                history = [say_line.spoken]
                conversing = True
                last = time.time()
            continue
        path = Path("/tmp/porch-utterance.wav")
        write_wav(path, audio)
        print("HEARD", flush=True)
        if lantern:
            lantern.state("thinking")
        try:
            text = nemotron(path, history)
        except Exception as exc:
            print(f"NEMOTRON_ERROR {exc}", flush=True)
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
        history.append(say_line.spoken)
        last = time.time()
        if pending is not None and rms(pending) >= floor and len(pending) > int(0.7 * SR):
            write_wav(path, pending)
            print("HEARD", flush=True)
            if lantern:
                lantern.state("thinking")
            try:
                text = nemotron(path, history)
            except Exception as exc:
                print(f"NEMOTRON_ERROR {exc}", flush=True)
                continue
            if text:
                try:
                    say_line(duplex, barge, floor, text)
                    history.append(say_line.spoken)
                except Exception as exc:
                    print(f"CHATTER_ERROR {exc}", flush=True)
                last = time.time()


if __name__ == "__main__":
    main()
