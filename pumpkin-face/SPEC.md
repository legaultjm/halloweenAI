# Pumpkin Face — Specification

Version 1.0 · Target: Jetson Orin Nano (8 GB shared CPU/GPU memory) · 7" display at 800×480

This document is the source of truth for the porch character's face. Code in this folder already implements it. Any change must keep every **MUST** below true and keep `tests/smoke_test.py` passing.

---

## 0. How to hand this to your AI (Cursor)

1. Unzip `pumpkin-face/` into your project repo, for example at `<repo>/face/`. Keep the `.cursor/rules/` folder; Cursor loads it automatically.
2. In Cursor, open a new Agent chat. Attach `SPEC.md`, `face_client.py` and your pipeline's entry file with `@`.
3. Paste this prompt and fill in the bracketed parts:

> Integrate the pumpkin face into our voice pipeline exactly as described in `@SPEC.md` section 7.
>
> - Our TTS is [name], at [sample rate] Hz, delivered as [bytes/int16/float, streaming or whole clip]. Audio is played by [current method].
> - Our LLM call is in [file/function], and it hands off to DeepSeek in [file/function]. Person detection comes from [camera module].
>
> Rules:
> - Do not modify `pumpkin_face.py` unless the spec requires it.
> - Do not add a browser, web server, image frames, video or GPU rendering for the face. Section 2 is a hard constraint.
> - Keep every face call fire-and-forget.
> - After the change, run `python3 face/tests/smoke_test.py` and `python3 face/example_pipeline.py` with the face running. Report the measured RSS of the face process.

4. When the agent finishes, verify on the Jetson with the checks in section 9.

---

## 1. Purpose

An animated jack-o'-lantern face on a 7" screen. It is the visible half of an LLM porch character. It must:

- Show the character's **mood** as chosen by the LLM.
- **Move its mouth in sync** with the TTS audio.
- Play short **one-shot reactions** (laugh, scream, startle).
- Look alive when idle.
- Do all of this while using as little memory and compute as possible. The LLM, TTS, camera pipeline and DeepSeek hand-off need the rest.

The look is a template file, not numbers copied into the renderer. `templates/pumpkin.json` is the carved pumpkin. A later `templates/witch.json` uses the same mood names (`idle`, `happy`, `sinister`, `angry`, `scared`, `sad`, `sleepy`) and the same trigger names (`laugh`, `scream`, `startle`). Launch with `--template pumpkin`. Swapping to a witch is `--template witch` and does not change the UDP messages or the talk loop. A template holds the shell, the base pose, the moods, the trigger poses, and the mouth shapes. It is numbers, not images.

## 2. Hard constraints (memory first)

The 8 GB on the Orin Nano is **shared between CPU and GPU**. Every MB the face uses is a MB the LLM, TTS or camera cannot.

| # | Constraint | Limit | Measured (v1.0) |
|---|---|---|---|
| M1 | Face process resident memory (RSS), steady state | **MUST ≤ 120 MB** (target ≤ 90 MB) | 83 MB, of which about 41 MB is the Python + numpy + pygame runtime |
| M2 | RSS growth over 6 s of flooded messages | **MUST ≤ 5 MB**; no unbounded growth ever | +0.2 MB |
| M3 | GPU / CUDA memory used by the face | **MUST be 0** | 0 (CPU-only SDL rendering) |
| M4 | Image, video or font assets on disk or in RAM | **MUST be none** (the HUD uses pygame's built-in font, only when enabled) | none |
| M5 | Speech queues | **MUST be bounded**: ≤ 2000 items, nothing scheduled > 30 s ahead | enforced (`MAX_QUEUE`, `MAX_LOOKAHEAD`) |
| C1 | CPU frame cost at 800×480 | **MUST ≤ 33 ms** (30 fps on one core); target ≤ 15 ms on the Orin | about 5 ms on an x86 dev box; expect about 2× on the Orin's ARM cores |
| C2 | Cores used | **MUST be single-threaded** | 1 |
| D1 | Python dependencies for the face | **MUST be numpy and pygame only** | ✓ |
| D2 | Pipeline-side dependencies | **MUST be numpy + stdlib**; `sounddevice` is optional (LipSyncPlayer only) | ✓ |

**Forbidden approaches**, each with the reason it is ruled out:

- **Chromium, Electron, Firefox or any web view.** These cost 300–600 MB or more for a single page.
- **Pre-rendered PNG or JPEG frame sequences, sprite sheets, GIF, MP4 or Lottie.** Decoded 800×480 frames are about 1.15 MB each. A mood/trigger library of about 100–180 frames costs 120–200 MB, and someone has to author it.
- **OpenGL, CUDA or GPU shaders.** These compete with the LLM and TTS for shared GPU memory.
- **Running the face inside the LLM or TTS process.** A crash or GIL stall in one would freeze the other.

**Memory-saving deployment (strongly recommended).** Boot to console and run the face on a bare X server instead of the GNOME desktop. GNOME holds several hundred MB. See README → "Run on boot without the desktop".

## 3. Architecture

```
 ┌──────────────── voice pipeline process (yours) ───────────────────┐
 │ mic → STT → LLM ⇄ DeepSeek → MoodTagParser → TTS → LipSyncPlayer  │
 │                       │ events           text  │      │ audio     │
 │                       └──────── FaceClient ◄────┘──────┘ levels   │
 └──────────────────────────────┬────────────────────────────────────┘
                                │ JSON over UDP 127.0.0.1:5005 (fire-and-forget)
 ┌──────────────────────────────▼────────────────────────────────────┐
 │ pumpkin_face.py (separate process): recv → update → render → flip │
 └───────────────────────────────────────────────────────────────────┘
```

- **P1.** The face is a **separate process**. The pipeline MUST NOT import `pumpkin_face.py`.
- **P2.** Transport is **UDP to localhost**. Sends are non-blocking, and failures are silently ignored. The pipeline MUST keep working when the face is down, and the face MUST keep animating when the pipeline is down.
- **P3.** Time is `time.monotonic()`, which on Linux is system-wide. A sender can stamp "show this mouth level at time T", and the face honours it exactly. This is how lip sync stays aligned without a shared buffer.

## 4. Visual design

- **Look.** Solid black background. A carved jack-o'-lantern made of two triangle eyes, a triangle nose (`--no-nose` removes it) and a jagged grin with square teeth. The carved holes glow as if lit by one candle inside: a hot center, deeper red toward the far edges, and a thin lit "cut wall" along the top edges. A faint ribbed pumpkin skin is lit by the spill. A soft glow (bloom) surrounds the holes.
- **Layout.** Designed in a 1024×600 box, scaled uniformly to fit any screen (800×480 → 0.78×) and centered. Portrait mounting works through an X rotation.
- **Rendering method.** Shapes are computed every frame from about 20 numeric parameters. The pygame passes are:
  1. Polygons.
  2. A per-channel candle falloff (multiply).
  3. A hot spot (add).
  4. A shape mask (multiply).
  5. A downscale/upscale blur for glow, which also draws the skin.
- **Precomputed buffers.** These are the only precomputed buffers, about 12 MB total: two 2×-screen light maps and one 1/8-size skin.

## 5. Behaviour

### 5.1 Moods

A mood loops until changed and blends into the next over about 0.1–0.3 s. If no `hold` is given, a mood other than idle returns to idle after `--mood-timeout` (default 20 s; 0 means hold forever).

| Mood | Eyes | Mouth | Light |
|---|---|---|---|
| `idle` | full triangles, random glances | gentle grin, slight crescent | warm orange, normal flicker |
| `happy` | crescent "^" bottoms (cheeks up) | big grin | brighter gold |
| `sinister` | narrowed, inner brows down, slow side-glance | wide lopsided smirk | **green**, uneasy flicker |
| `angry` | sharp inward slant, smaller | frown, bigger teeth, open | **red**, fast flicker, tremble; nose flares |
| `scared` | wide, worried brows | small open "o", frown | pale orange, tremble |
| `sad` | outer corners droop, gaze down | frown, small | dim |
| `sleepy` | half-shut, slow blinks | nearly closed | very dim, slow flicker |

Accepted aliases: `neutral`→idle; `devious`/`evil`/`sly`→sinister; `surprised`/`afraid`→scared; `mad`→angry; `tired`→sleepy; `laughing`→laugh trigger + happy.

### 5.2 States

States are orthogonal to mood: the face can think while sinister.

| State | Set when | Effect |
|---|---|---|
| `idle` | nothing happening | random gaze. After `--sleep-after` s (default 120, 0 = never) of no activity, it shows `sleepy` until any message arrives |
| `listening` | mic open / person detected | eyes slightly wider and attentive, gaze near center |
| `thinking` | the LLM is generating | eyes up-right, mouth pursed to one side, extra flicker. This hides LLM latency |
| `talking` | optional | inferred automatically from audio level; it's fine never to send it |
| `sleeping` | forced attract mode | sleepy until another state is set |

### 5.3 Triggers (one-shot)

A trigger plays once, then the current mood resumes. A new trigger replaces a running one.

| Trigger | Default length | Description |
|---|---|---|
| `laugh` | 2.6 s | **Whole face**: eyes squeeze to "^", mouth pumps "ha-ha" at about 5 Hz, the head bounces and tilts, and the glow pulses |
| `scream` | 2.2 s | Eyes huge, mouth wide open with teeth, red-white flare, strong shake |
| `startle` | 0.9 s | An instant jump up, wide eyes and an "O" mouth with a white flash, then a settle |

### 5.4 Speech

- **S1. The jaw opens from audio level**, mapped from dBFS (−50 → 0, −12 → 1). Attack is 25 ms and release 75 ms. Speech also brightens the candle slightly.
- **S2. Visemes are optional shape hints**, each held 200 ms: `closed`, `slight`, `wide`, `round` (O), `teeth` (E), `bite` (F/V). Common phoneme names (`aa`, `oo`, `ee`, `f`, `m`, `sil`…) are mapped. With amplitude present, visemes shape the mouth and amplitude drives the opening. Without amplitude, visemes drive both.
- **S3. The mouth closes** within 0.22 s of the last level, and `envelope()` always ends with a 0.
- **S4. Mouth-to-sound offset MUST be ≤ ±50 ms** after tuning. `amp_delay_ms` adjusts it live: positive moves the mouth later, negative earlier.

### 5.5 Idle life (always on)

- Blinks every 2.2–6 s, with a 15% chance of a double blink. Angry blinks less, and sleepy blinks slowly. There are no blinks during a scream or startle.
- Gaze saccades every 1.2–3.8 s. A `look` message overrides it, for example from a camera person box.
- An occasional micro-smirk in idle.
- Breathing scale of ±0.6%.
- Candle flicker with random dips.

## 6. Control protocol

JSON over UDP to `127.0.0.1:5005`. Each datagram is one object or an array of objects. Unknown or bad messages are ignored with a log line, and the face never crashes on input. `t` is `time.monotonic()` on the same machine and defaults to "now".

| Message | Fields |
|---|---|
| `{"type":"mood","name":…,"hold":s}` | `hold` is optional |
| `{"type":"state","name":…}` | idle, listening, thinking, talking, sleeping |
| `{"type":"trigger","name":…,"duration":s}` | laugh, scream, startle |
| `{"type":"amp","v":0..1,"t":…}` | a single mouth level |
| `{"type":"env","fps":n,"values":[…],"t":start}` | a level sequence; keep it ≤ 240 values per datagram |
| `{"type":"viseme","name":…,"t":…}` | one shape hint |
| `{"type":"visemes","seq":[[sec,name],…],"t":start}` | a timed list of hints |
| `{"type":"look","x":-1..1,"y":-1..1,"hold":s}` | eye direction |
| `{"type":"config", …}` | `amp_delay_ms`, `speak_gain`, `mood_timeout`, `sleep_after`, `default_mood`, `hud` |

## 7. Integration contract (what the pipeline must do)

Use `face_client.py`. Do not hand-roll the protocol unless you have to.

1. **Create one `FaceClient()`** at startup. It's cheap and thread-safe.
2. **Before the LLM call**, call `face.state("thinking")`. **While capturing the mic** or when the camera sees a person, call `face.state("listening")`. **When the turn ends**, call `face.state("idle")`.
3. **Pass LLM output through `MoodTagParser`.**
   - Send only `("text", …)` items to TTS.
   - Pass `("event", …)` items to `face.dispatch()`.
   - Preferred: group by sentence, as `example_pipeline.py` does, so a mood lands on the sentence it precedes.
   - Apply this to the DeepSeek hand-off output too.
4. **Add `SYSTEM_PROMPT_SNIPPET`** to the system prompt of every model that speaks as the character. That includes DeepSeek, if its text is spoken.
5. **Play TTS audio through `LipSyncPlayer`.** Use `feed(chunk)` for streaming or `play(pcm)` for whole clips. Call `stop()` on barge-in.
   - If audio must be played by something else, call `face.envelope(pcm, sr, start_at=time.monotonic())` at the moment playback starts.
   - If the TTS exposes phoneme timings, also send `face.visemes(...)`.
6. **Optional:** call `face.look(x, y)` from the camera's person-box center (−1..1), at most about 10 times per second.
7. **Never** await, retry or check the result of a face call. **Never** block the audio thread on anything but `FaceClient.send`.

## 8. Deployment

- **Install:** `sudo apt install python3-pygame python3-numpy libportaudio2 xinit`. Add `pip3 install sounddevice` if you use LipSyncPlayer.
- **Display:** the Orin Nano dev kit outputs DisplayPort, so use an **active** DP-to-HDMI adapter for the 7" panel.
- **Run:** `python3 pumpkin_face.py` runs fullscreen at native resolution. For an 800×480 dev window, use `--windowed`.
- **Boot:** `kiosk/pumpkin-face.service` uses bare X with no cursor, no blanking and automatic restart. The desktop alternative is `kiosk/pumpkin-face.desktop`. Steps are in the README.
- **Low-power fallback:** `--fps 24 --fx low`.

## 9. Acceptance tests

Automated (headless, any Linux box): `python3 tests/smoke_test.py` must print `ALL PASSED`. It covers:

- the parser
- the audio-level mapping
- every mood, alias, trigger and viseme over UDP
- timestamped lip-sync timing
- the M1, M2 and M5 memory limits
- the C1 frame cost

On the Jetson, by hand:

1. `python3 pumpkin_face.py --demo --hud` runs fullscreen. The HUD shows ≥ 28 fps while the LLM is loaded.
2. `ps -o rss= -p $(pgrep -f pumpkin_face.py)` reports ≤ 120000 (KB) after 10 minutes of the pipeline running.
3. `nvidia-smi` is not available on Jetson, so use `tegrastats` instead. Starting or stopping the face must not change GPU memory in a meaningful way.
4. Speak a long sentence. The mouth moves with syllables and closes in pauses. Tune `amp_delay_ms` until there is no visible lead or lag.
5. Kill the face mid-sentence. The pipeline keeps talking. Restart the face; it resumes on the next message.
6. Each LLM tag produces the right face, and triggers return to the prior mood.

## 10. Changing the face

- **New mood:**
  1. Add an entry to `MOODS` in `pumpkin_face.py`, listing only the parameters that differ from `BASE`.
  2. Add the name to `MOODS` in `face_client.py`.
  3. Add the name to `SYSTEM_PROMPT_SNIPPET`.
  4. Add it to the smoke test.
- **Parameters** (meaning and typical range):

| Group | Parameter | Typical range | Meaning |
|---|---|---|---|
| Eyes | `eye_open` | 0–1 | how open the eyes are |
| Eyes | `eye_scale` | 0.9–1.3 | eye size |
| Eyes | `brow_y` | −1.3 (none) to −0.6 (heavy) | height of the brow cut |
| Eyes | `brow_slope` | + angry, − sad | brow angle |
| Eyes | `cheek` | 0–0.7 | happy crescent |
| Mouth | `smile` | −1 to 1.1 | frown to grin |
| Mouth | `skew` | −0.5 to 0.5 | lopsided smirk |
| Mouth | `mouth_open` | 0–1 | how open the mouth is |
| Mouth | `mouth_width` | 0.55–1.2 | mouth width |
| Mouth | `round` | 0.45 (O) to 1.1 (pointy) | mouth shape |
| Mouth | `teeth` | 0.6–1.6 | tooth size |
| Light | `r`, `g`, `b` | 0–255 | candle color |
| Light | `bright` | 0.5–1.9 | brightness |
| Light | `flicker` | 0.45–1.8 | flicker strength |
| Light | `tremble` | 0–1 | shake |

- **Any change** must keep section 2 true. Re-run the smoke test and update the "Measured" column if the numbers move.

## 11. Non-goals

- No audio inside the face process. The pipeline owns all audio.
- No networked or multi-machine operation in production. Remote control (`--host 0.0.0.0`) is for development only, and lip-sync timestamps are not valid across machines.
- No asset-based art.
