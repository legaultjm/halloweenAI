# Pumpkin Face

A jack-o'-lantern face for the porch LLM character. It's drawn procedurally in pygame, with no image or video assets.

- **Two processes, loosely coupled.** `pumpkin_face.py` draws the face. Your pipeline sends it tiny UDP messages through `face_client.py`. If either one crashes, the other keeps running.
- **Footprint.** About 80 MB RAM, including Python, numpy and pygame. Render cost is about 4–5 ms per frame on a desktop CPU, so expect roughly 2× that on the Orin's ARM cores. The default is 30 fps.
- **Moods** loop until changed: `idle`, `happy`, `sinister`, `angry`, `scared`, `sad`, `sleepy`. Moods blend smoothly into each other.
- **States:** `idle`, `listening`, `thinking`, `talking`, `sleeping`.
- **Triggers** play once and then return to the mood: `laugh` (whole face), `scream`, `startle`.
- **Speech.** Audio level drives the jaw continuously. The optional visemes `closed`, `slight`, `wide`, `round`, `teeth` and `bite` shape the mouth.
- **Idle life.** The face blinks (sometimes twice), its gaze drifts, it smirks now and then, and the candle flickers. After 2 minutes with no activity it falls asleep and wakes on the next message.

```
pumpkin_face.py        the face (run this on the display)
face_client.py         FaceClient, LipSyncPlayer, MoodTagParser, prompt snippet, demo
example_pipeline.py    LLM stream -> tags -> TTS -> speaker + mouth, with stand-ins
kiosk/                 boot-to-face service and desktop autostart
.cursor/rules/         integration rules for Cursor's agent
```

## Quick start

```bash
# Jetson (JetPack 6 / Ubuntu 22.04)
sudo apt install python3-pygame python3-numpy libportaudio2
pip3 install sounddevice            # only needed for LipSyncPlayer

python3 pumpkin_face.py --windowed --demo --hud   # 800x480 window cycling every mood
python3 pumpkin_face.py                            # fullscreen on the 7" display
python3 face_client.py demo --audio                # in a 2nd terminal: drive it over UDP
```

**Test keys** (with a keyboard attached):

- `1`–`7`: moods
- `L`: laugh, `S`: scream, `T`: startle
- `Space`: fake talk
- `Q`/`W`/`E`: idle/listening/thinking
- `H`: HUD, `D`: demo
- `Esc`: quit

**Developing over SSH from Cursor.** Run the face on the Jetson with `--host 0.0.0.0`. Then point `FaceClient("JETSON_IP")` at it from your laptop. Mouth timestamps assume the same machine, so for remote testing use moods and triggers, not lip sync.

## Wiring it into the pipeline

```python
from face_client import FaceClient, LipSyncPlayer, MoodTagParser, SYSTEM_PROMPT_SNIPPET

face = FaceClient()                         # 127.0.0.1:5005, fire-and-forget
player = LipSyncPlayer(face, sample_rate=22050)

face.state("listening")                     # mic open / person detected
face.state("thinking")                      # LLM is generating (hides latency)

parser = MoodTagParser()
for chunk in llm.stream(prompt):            # your LLM / DeepSeek hand-off
    for kind, val in parser.feed(chunk):
        if kind == "event":
            face.dispatch(val)              # {"type":"mood",...} or {"type":"trigger",...}
        else:
            tts_queue.put(val)              # only clean text goes to TTS

# wherever TTS audio comes out:
player.feed(pcm_chunk)                      # streaming chunks; mouth follows what the speaker plays
player.wait()
face.state("idle")
```

`example_pipeline.py` adds one refinement: it groups text into sentences, so a mood tag changes the face when the TTS reaches that sentence. Without grouping, the tag fires the moment the LLM emits it.

### Lip sync, three ways

1. **`LipSyncPlayer` (recommended).** Your pipeline plays audio through it with `feed()` or `play()`. It measures the exact samples going to the speaker. It stamps each level with the time the sound actually leaves the speaker, using PortAudio's output (DAC) timing, so speaker buffering is already accounted for. It also accepts int16 bytes, int16 arrays or float arrays, and `stop()` handles barge-in.
2. **`face.envelope(pcm, sr, start_at=time.monotonic())`.** Use this if your TTS library plays the audio itself. Call it right as playback starts, and it sends the whole mouth track ahead of time.
3. **Visemes.** Use these if your TTS gives phoneme or viseme timings. Call `face.visemes([(0.00, "closed"), (0.08, "wide"), (0.21, "round"), ...], start_at=...)`. Amplitude still drives the jaw, and visemes set the shape. Common phoneme names such as `aa`, `oo`, `ee`, `f` and `m` are mapped automatically.

**If the mouth runs early or late,** tune it live without restarting:

```python
face.config(amp_delay_ms=40)    # + = mouth later, - = mouth earlier
```

Once it looks right, bake the value into the face's launch flags with `--amp-delay-ms 40`.

## LLM prompt

Add `face_client.SYSTEM_PROMPT_SNIPPET` to the system prompt. It teaches the model these tags:

```
[mood:idle] [mood:happy] [mood:sinister] [mood:angry] [mood:scared] [mood:sad] [mood:sleepy]
[laugh] [scream] [startle]
```

The parser strips tags even when they're split across stream chunks. It drops unknown moods silently and leaves ordinary brackets alone. It also accepts aliases: `devious` and `evil` map to sinister, `neutral` to idle, `surprised` to scared, and `laughing` to laugh plus happy.

## Message protocol (if you skip face_client.py)

JSON over UDP to `127.0.0.1:5005`. Each datagram is one object or an array of objects. `t` is optional and means `time.monotonic()` on the same machine.

| Message | Effect |
|---|---|
| `{"type":"mood","name":"angry","hold":10}` | Sets the mood. `hold` is the number of seconds before returning to idle. It defaults to `--mood-timeout`, 20 s, and 0 means hold forever. |
| `{"type":"state","name":"thinking"}` | Sets the state: idle, listening, thinking, talking or sleeping. |
| `{"type":"trigger","name":"laugh","duration":2.6}` | One-shot laugh, scream or startle. |
| `{"type":"amp","v":0.7,"t":...}` | One mouth level from 0 to 1. |
| `{"type":"env","fps":60,"values":[...],"t":...}` | A sequence of mouth levels starting at `t`. |
| `{"type":"viseme","name":"round","t":...}` | Mouth shape hint, held for 200 ms. |
| `{"type":"visemes","seq":[[0.0,"closed"],[0.1,"wide"]],"t":...}` | A timed sequence of viseme hints. |
| `{"type":"look","x":0.5,"y":-0.2,"hold":2}` | Points the eyes, for example from your camera's person box. |
| `{"type":"config","amp_delay_ms":40,"speak_gain":1.2,"sleep_after":120,"hud":true}` | Live tuning. |

## Face options

| Flag | Default | Notes |
|---|---|---|
| `--windowed` | off | Opens an 800×480 window instead of fullscreen. |
| `--size 800x480` | native | Forces the resolution. The face scales to fit any size. |
| `--fps 30` | 30 | Use 24 to save CPU. |
| `--fx low` | high | `low` drops the glow pass. |
| `--amp-delay-ms` | 0 | Lip-sync offset. |
| `--speak-gain` | 1.15 | Sets how wide the jaw opens for the same audio level. |
| `--mood-timeout` | 20 | 0 means moods hold until changed. |
| `--sleep-after` | 120 | 0 disables sleep mode. |
| `--no-nose` | off | Eyes and mouth only. |
| `--host` / `--port` | 127.0.0.1 / 5005 | UDP bind address. |
| `--demo` / `--hud` | off | Demo cycle and stats overlay. |

**Adding or tweaking a mood.** Each mood in `MOODS` (in `pumpkin_face.py`) lists only the parameters that differ from `BASE`:

- **Eyes:** `eye_open`, `brow_y`, `brow_slope` (+ angry, − sad), `cheek` (happy crescent), `eye_scale`.
- **Mouth:** `smile` (− frown), `skew` (smirk), `mouth_open`, `mouth_width`, `round`, `teeth`.
- **Light:** `r`, `g`, `b`, `bright`, `flicker`, `tremble`.

## Jetson Orin Nano setup

- **Display.** The Orin Nano dev kit's video output is DisplayPort, so a 7" HDMI panel needs a DP-to-HDMI adapter. Use an active one, because passive adapters are hit-or-miss on this board. Fullscreen uses whatever resolution X reports. If the panel comes up wrong, set it with `xrandr` (check `xrandr` for the output name). If you can't change it, run with `--size 800x480`.
- **Portrait mounting.** Rotate in X with `xrandr --output <name> --rotate left`. The face re-fits automatically.

### Run on boot without the desktop (saves the most memory)

GNOME by itself holds several hundred MB. NVIDIA's own guidance for Jetson memory headroom is to boot to console. The face only needs a bare X server:

```bash
sudo apt install xinit
sudo systemctl set-default multi-user.target          # boot to console (undo: graphical.target)
# allow a non-root user to start X from a service:
printf 'allowed_users=anybody\nneeds_root_rights=yes\n' | sudo tee /etc/X11/Xwrapper.config
# edit kiosk/pumpkin-face.service: replace YOUR_USER (twice)
sudo cp kiosk/pumpkin-face.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now pumpkin-face
```

The service starts X with no cursor and screen blanking off, and restarts the face if it ever exits. View logs with `journalctl -u pumpkin-face -f`.

### Or keep the desktop (simpler)

1. Copy `kiosk/pumpkin-face.desktop` to `~/.config/autostart/`, fixing `YOUR_USER`.
2. Turn on auto-login in Settings → Users.
3. Stop screen blanking:

```bash
gsettings set org.gnome.desktop.session idle-delay 0
gsettings set org.gnome.desktop.screensaver lock-enabled false
```

## Troubleshooting

- **Nothing reacts to messages.** Run `python3 face_client.py mood angry` on the Jetson. If that works, the problem is on the pipeline side. If it doesn't, check that the face is running and nothing else is bound to port 5005.
- **The mouth barely moves.** Your TTS may be quiet. Raise `speak_gain`, or adjust `floor_db`/`ceil_db` in `levels()`. The default range is −50 to −12 dBFS.
- **Choppy on the Orin under load.** Try `--fps 24 --fx low`. The face uses one CPU core and no GPU, so it doesn't compete with the LLM or TTS for CUDA memory.
- **Running headless for tests.** Use `SDL_VIDEODRIVER=dummy`.
