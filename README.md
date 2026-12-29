# 🎃 Pete the Pumpkin

**A talking jack-o'-lantern that sees your costume, roasts it, and holds a conversation.**

Pete lives on a front porch. When a trick-or-treater walks up, he calls them over, looks at what they are wearing, makes a joke about it, and talks back when they answer. When they leave, he says goodbye. His face is a carved pumpkin on a 7 inch screen, and his mouth follows his voice.

[![Pete on the porch: an orange pumpkin with a glowing green face on its screen](docs/pete-video.jpg)](https://youtu.be/Sp0g0xyciio)

**[▶ Watch Pete in action](https://youtu.be/Sp0g0xyciio)** (under a minute, on YouTube)

## What a visit looks like

![Drawing of Pete on the porch, inviting a visitor who is close enough for the camera](docs/porch-outcome.svg)

1. **Someone walks up.** The camera checks for people about every two seconds. A visit opens when a person fills about a fifth of the frame, so passers-by on the sidewalk don't set him off.
2. **Pete invites them over.** *"Hey. The pumpkin is talking. Come closer."* This line is ready-made, so he doesn't wait on a model to write it.
3. **He looks at the costume.** A vision model describes it in the background while he is talking.
4. **They talk.** Pete replies to what they say and ends with a question. If they stay quiet, he roasts the costume anyway, then tries up to two more questions.
5. **They leave.** About four seconds after they are gone, he says goodbye and forgets the conversation.

Pete has two personalities, set by `ROASTER` in [`porch_talk.py`](porch_talk.py):

| Setting | Who it is for | Style |
|---|---|---|
| `"g"` (default) | Kids aged 5 to 13 | Silly and specific: the hat, the tail, the cape that is a towel |
| `"pete"` | Grown-ups | Dry and clever: treats your costume as an argument and finds the hole in it |

Both are prompted to stay G-rated: no swearing, cruelty, gore, or real threats.

## How it works

A small Jetson on the porch does the seeing, hearing, and face. A gaming PC in the house writes and speaks the lines. One cloud model describes costumes.

```mermaid
flowchart LR
    subgraph porch [Porch: Jetson Orin Nano]
        cam[Camera] --> yolo[YOLOv8n<br/>is someone close?]
        mic[Microphone] --> aec[Echo cancel] --> stt[Moonshine<br/>speech to text]
        spk[Speakers]
        face[Pumpkin face]
    end
    subgraph house [House: PC with RTX 5090]
        llm[Artemis 31B<br/>writes the line]
        tts[Chatterbox-Turbo<br/>speaks the line]
    end
    cloud[Qwen3-VL on DeepInfra<br/>describes the costume]
    yolo -->|visit opens| llm
    cam -->|photo during a visit| cloud
    cloud -->|costume description| llm
    stt -->|what they said| llm
    llm --> tts
    tts --> spk
    tts -->|mouth movement| face
    llm -->|mood| face
```

A few details that make it feel alive:

- **Talking never waits for looking.** The newest costume description is added to the prompt whenever it is ready.
- **You can interrupt him.** Echo cancellation removes Pete's own voice from the microphone, cutting it by 29 dB in testing. About a second of loud speech stops him mid-line.
- **The face acts.** The language model writes tags such as `[mood:sinister]` and `[laugh]`. They are stripped from the speech and sent to the face, which laughs only while the voice is laughing.
- **The box is tuned.** A filter cuts the hum of the speaker enclosure before playback.

## Try the face on your own computer

![Six of Pete's faces: sinister, happy, and angry on top; scared, sad, and laughing below](docs/pete-moods.png)

*Pete's face, drawn live in code with no image files. Top: sinister (his default), happy, angry. Bottom: scared, sad, laughing.*

The face runs by itself, with no Jetson, GPU, or API key:

```bash
cd pumpkin-face
pip install numpy pygame
python3 pumpkin_face.py --windowed --demo --hud
```

If `pygame` won't install on a very new Python, use `pygame-ce` instead. Press `1` to `7` for moods, `L` to laugh, `Space` to fake talking, and `Esc` to quit. The [face README](pumpkin-face/README.md) covers the message protocol and how to connect it to your own project.

## Build the whole porch

> [!NOTE]
> This was built for one porch. Device names and tuning are written into the code, and there is no one-step installer. Treat it as a working example to adapt.

### Hardware

| Part | Used here |
|---|---|
| Porch computer | Jetson Orin Nano Super, 8 GB, JetPack 6.2.2 |
| Screen | 7 inch, 800×480, on DisplayPort (HDMI panels need an adapter) |
| Camera | Innomaker U20CAM-1080p-WDR, mounted upside down |
| Microphone | CMTECK USB |
| Speakers | USB, in an enclosure |
| House computer | Windows PC with WSL and an RTX 5090 |

### 1. Start the models on the PC

**The writer.** [`get-artemis.sh`](snapshots/get-artemis.sh) downloads the Artemis model, and [`start-artemis.sh`](snapshots/start-artemis.sh) serves it with llama.cpp on port 8000. The start script first stops a container named `vllm`; remove that line if you don't have one.

**The voice.** With [Chatterbox](https://github.com/resemble-ai/chatterbox) installed, run this from the project folder. It listens on port 8001.

```bash
VOICE_REF=voices/dracula.wav python3 chatterbox_server.py
```

Neither server has a password, so keep both on your home network.

### 2. Set up the Jetson

Install the Python packages: `numpy`, `scipy`, `pillow`, `sounddevice`, `tokenizers`, `pywebrtc-audio`, `pygame`, and a Jetson build of ONNX Runtime with CUDA. You also need Weston, which shows the face without a desktop.

Then build the camera program, which needs the `libusb-1.0` development files:

```bash
gcc -O2 -o porch_grab porch_grab.c -lusb-1.0
```

Add the two local models:

| Model | Where it goes |
|---|---|
| YOLOv8n, exported to ONNX | `models/yolov8n.onnx`, or any path set in `PORCH_YOLO` |
| Moonshine Base, ONNX | `~/models/moonshine-base`, set as `ROOT` in `moonshine_gpu.py` |

Finally, create a `.env` file with your [DeepInfra](https://deepinfra.com) key and the PC's address. Git ignores this file.

```
DEEPINFRA_API_KEY=your-key-here
PORCH_PC=your-pc-address
```

### 3. Change these to match your setup

| Setting | File |
|---|---|
| Microphone and speaker names | `porch_audio.py` |
| Camera USB ID | `porch_grab.c` |
| `CLOSE_FRAC`, how close counts as a visit | `porch_sight.py` |

### 4. Measure the echo, then wake him up

Run the first command in silence. Talk over the sound during the second. Interrupting Pete stays off until both pass.

```bash
python3 measure_aec.py quiet
```

```bash
python3 measure_aec.py talk
```

```bash
python3 -u porch_talk.py
```

## Privacy

Pete has a camera and a microphone, and many of his visitors are children. If you build one, know what it does:

- **Photos leave the house.** While someone is close, photos go to DeepInfra to describe the costume, as often as every two seconds.
- **Photos are saved.** The Jetson keeps the most recent 90 frames, about three minutes' worth, in `captures/`. They stay there after he is switched off.
- **Conversations are logged as text.** `logs/` keeps what visitors said, what Pete said, and the costume descriptions until you delete it.
- **Voices stay home.** Speech is turned into text on the Jetson and answered on the PC.

Git ignores `captures/` and `logs/`. Put up a sign so visitors know, and clear both folders after the night.

## What's in here

| Path | What it does |
|---|---|
| [`porch_talk.py`](porch_talk.py) | The main program: visits, personalities, and conversation |
| [`porch_sight.py`](porch_sight.py) | Finds people and gets the costume description |
| [`porch_audio.py`](porch_audio.py) | Microphone, speakers, echo cancellation, and tuning |
| [`porch_grab.c`](porch_grab.c) | Reads the camera directly, because the standard Linux driver couldn't start it |
| [`moonshine_gpu.py`](moonshine_gpu.py) | Speech to text on the Jetson's GPU |
| [`chatterbox_server.py`](chatterbox_server.py) | The voice server for the PC |
| [`pumpkin-face/`](pumpkin-face/) | The animated face, usable by itself |
| [`voices/`](voices/) | Pete's voice reference clip |
| [`SPEC.md`](SPEC.md) | Detailed design notes |
| [`test-results.md`](test-results.md) | Hardware tests from the build |

## Credits

- **Voice:** modeled on Peter John Keeble's public domain [LibriVox](https://librivox.org) reading of *Dracula*
- **Writing:** [Artemis 31B v1.2](https://huggingface.co/bartowski/TheDrummer_Artemis-31B-v1.2-GGUF) by TheDrummer, run with [llama.cpp](https://github.com/ggml-org/llama.cpp)
- **Speech:** [Chatterbox-Turbo](https://huggingface.co/ResembleAI/chatterbox-turbo) by Resemble AI
- **Hearing:** [Moonshine Base](https://huggingface.co/onnx-community/moonshine-base-ONNX)
- **Sight:** [YOLOv8n](https://docs.ultralytics.com/models/yolov8/) by Ultralytics and [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct)

## License

The code in this repo is under the [MIT License](LICENSE). The models Pete uses are not included and have their own licenses. In particular, YOLOv8 is AGPL-3.0, so check its terms before you share or sell something built with it.
