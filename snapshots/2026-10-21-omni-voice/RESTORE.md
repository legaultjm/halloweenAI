# Snapshot: working porch before a new language model

Taken 2026-10-21, while Pete was talking. The voice is the part to protect. This folder is the way back if another language model is worse.

The containers were left running. Going back does not require a new image if those containers still exist.

## What was running

- Jetson, with this project in `~/halloweenAI`.
- `python3 -u porch_talk.py` sends microphone wavs to Nemotron and speech text to Chatterbox.
- The carved pumpkin is `pumpkin_face.py --template pumpkin`, shown by Weston with `pumpkin-face/weston.ini`.
- The house PC runs both models in WSL Ubuntu.
- Container `vllm`, image `vllm/vllm-openai:cu130-nightly`, port 8000.
- Container `chatterbox`, image `chatterbox-ready`, port 8001.
- Nemotron hears the wav. There is no separate speech-to-text program.
- Chatterbox speaks. The clip mounted at `/voices/countess.wav` is the same file as `voices/dracula.wav`.

## Files that match this snapshot

| File | SHA-256 |
|---|---|
| `voices/dracula.wav` and the mounted `countess.wav` | `99b5e088c9753c70a7d5c1155613df6e5c8f3d88c2e9d6e7b0a51324751471a8` |
| `chatterbox_server.py` here, and on the house PC | `500dabd013bf4386b07e0ca9f39d5b00f18d79fb742cfe62165d54a01773659e` |

`chatterbox_server.py` in this folder is that exact file. `porch_talk.py` is the same program with the PC's address replaced by `YOUR_PC_IP`; set it before use. The voice wav stays at `voices/dracula.wav`.

## Put the voice and the brain back

On the 5090, from WSL, start the saved containers. Do not remove them while trying another model. Stopping them is enough.

```bash
docker start vllm
docker start chatterbox
```

Wait until port 8000 answers. Chatterbox answers on 8001 as soon as the process is up. `VOICE_REF` is already `/voices/countess.wav`.

If the `vllm` container is gone, recreate it with the same serve flags. The weights stay in `~/.cache/huggingface`.

```bash
docker run -d --name vllm --gpus all -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:cu130-nightly \
  nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4 \
  --served-model-name Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4 \
  --quantization modelopt \
  --dtype bfloat16 \
  --kv-cache-dtype fp8 \
  --enforce-eager \
  --max-model-len 16384 \
  --max-num-seqs 1 \
  --gpu-memory-utilization 0.80 \
  --limit-mm-per-prompt '{"image":1,"audio":1}' \
  --trust-remote-code
```

If the `chatterbox` container is gone, recreate it from the saved image. Do not pip-install over that image. The float patches and the torch build live in `chatterbox-ready`.

```bash
docker run -d --name chatterbox --gpus all -p 8001:8001 \
  -e VOICE_REF=/voices/countess.wav \
  -v /path/to/chatterbox_server.py:/app/server.py:ro \
  -v /path/to/dracula.wav:/voices/countess.wav:ro \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  --entrypoint python3 chatterbox-ready /app/server.py
```

On the Jetson, copy `porch_talk.py` from this folder over `~/halloweenAI/porch_talk.py`, then start it with `python3 -u porch_talk.py`. That file still posts audio to port 8000 and text to port 8001.

Echo cancellation for that loop is `delay_ms` 120, rate 48000, barge-in on. The USB speaker stays at maximum. Playback stays a single peak normalize to 0.95, with no per-chunk gain.
