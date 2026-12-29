#!/usr/bin/env python3
"""
End-to-end wiring example: LLM stream -> mood tags -> TTS -> speaker + mouth.

Replace `llm_stream()` and `tts()` with your real model calls. Everything else
is the pattern to copy into your pipeline.

    python3 pumpkin_face.py --windowed &     # the face
    python3 example_pipeline.py              # this script
"""
import re
import time

from face_client import FaceClient, MoodTagParser, _babble

try:
    from face_client import LipSyncPlayer
except ImportError:  # pragma: no cover
    LipSyncPlayer = None

SR = 22050  # your TTS sample rate (Piper voices are usually 22050)


def llm_stream(prompt):
    """Stand-in for your streaming LLM. Yields text chunks with mood tags."""
    reply = ("[mood:sinister] Ohhh, a little ghoul wants candy, does it? "
             "[mood:happy] Fine, fine. Take two! [laugh] "
             "[mood:angry] But not three. Never three!")
    for i in range(0, len(reply), 7):
        time.sleep(0.02)
        yield reply[i:i + 7]


def tts(text):
    """Stand-in for your TTS. Return (pcm, sample_rate). Swap in Piper, etc."""
    words = max(1, len(text.split()))
    return _babble(0.28 * words, SR, seed=len(text)), SR


def sentences(items):
    """Group parser output into (events, sentence) units so a mood change lands
    on the sentence it was written before."""
    events, text = [], ""
    for kind, val in items:
        if kind == "event":
            if text.strip():
                yield events, text
                events, text = [], ""
            events.append(val)
        else:
            text += val
            while True:
                m = re.search(r"[.!?]+\s", text)
                if not m:
                    break
                yield events, text[:m.end()]
                events, text = [], text[m.end():]
    if text.strip() or events:
        yield events, text


def respond(face, player, prompt):
    face.state("thinking")
    parser = MoodTagParser()

    def parsed():
        for chunk in llm_stream(prompt):
            yield from parser.feed(chunk)
        yield from parser.flush()

    first = True
    for events, sentence in sentences(parsed()):
        if first:
            face.state("talking")
            first = False
        for ev in events:
            face.dispatch(ev)
        if not sentence.strip():
            continue
        pcm, sr = tts(sentence.strip())
        print(f"say: {sentence.strip()!r}  events={events}")
        if player:
            player.play(pcm)                 # audio + mouth, synced to the speaker
        else:
            time.sleep(face.envelope(pcm, sr))  # no audio device: mouth only
    face.state("idle")


def main():
    face = FaceClient()
    player = None
    if LipSyncPlayer:
        try:
            player = LipSyncPlayer(face, sample_rate=SR)
        except Exception as e:  # noqa: BLE001
            print("Audio output unavailable, mouth only:", e)
    face.state("listening")
    time.sleep(1.0)
    respond(face, player, "trick or treat!")


if __name__ == "__main__":
    main()
