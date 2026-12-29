# Component tests

Recorded 21 Oct 2026.

## Camera — pass

- `/dev/video0` name: `HD Webcam eMeet C950: HD Webcam`. `/dev/video1` has no capture formats and was not used.
- File: `tests/camera.jpg`
- JPEG, 640x480, 126784 bytes.
- The picture shows a wooden desk, a gray A3 cutting mat, black cables, a sheet of paper, and black headphones. It is not a black frame.

## Microphone — pass

- Card 3 is `CMTECK`, capture only. It was unplugged and the card disappeared, then returned when it was plugged back in.
- Silence take: `tests/silence.wav`, peak 324, rms 40.
- Spoken take: `tests/speech3.wav`, 48000 Hz, 16-bit stereo, 10.0 seconds, peak 2873, rms 258.
- Playback of that take was heard. The mic is the CMTECK device.

## Display — pass

- Connector `card1-DP-1` is connected. The listed modes start with `800x480`. The framebuffer is 800×480.
- `nvidia-drm` was not loaded at boot, so the panel reported no signal until `modprobe nvidia-drm`.
- The panel shows the text console. That was confirmed by looking at the screen.

## Speakers — pass

- Card 2 is `USB AUDIO`, playback only.
- `aplay -D hw:2,0` of the spoken take exited 0, and the recording was heard from those speakers.

## Nemotron Omni — text and sight pass, hearing fails the exact sentence

- Served as `Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4` on port 8000. GPU memory about 22842 MiB of 32607 MiB.
- `modelctl` passes `--language-model-only`, which disables image and audio. The running server was started without that flag and with `--limit-mm-per-prompt {"image":1,"audio":1}`.
- Text, with thinking turned off: HTTP 200. The reply is the word orange.
- Sight: HTTP 200. The reply names the wooden table, the gray cutting mat, the black wires, and the paper. Those objects are in the JPEG.
- Blank frame, 640×480 black JPEG: HTTP 200. The reply is "The camera is facing a black screen." It does not repeat the room description.

## Hearing — fail

- Spoken take `tests/speech3.wav` was sent with thinking turned off. HTTP 200.
- Transcript: "Pumpkin test 123 Pumpkin test 2123 Pumpkin test 123".
- The required words are "pumpkin test one two three" in that order. "123" is not those words, and the phrase is repeated and altered. Fail.
- Silence take sent the same way returned an empty transcript. It did not produce the pumpkin sentence.

## Chatterbox-Turbo — serving

- First load, including the weight download, was 25.6 seconds. The next load from cache was 4.5 seconds.
- A throwaway line, "The porch is awake.", generated in 1.475 seconds. The WAV is 1.24 seconds at 24000 Hz, not silence.
- The built-in sample voice is in use. The server is on port 8001 of the house PC. Nemotron stayed up on port 8000.

## Live porch loop — pass

Confirmed in person at the microphone, speakers, and panel on 21 Oct 2026.

- Microphone. A five-second quiet take had rms 38. The spoken sentence after that had rms 421 and peak 8344.
- Tone. The 440 Hz file played on the USB speakers, and it was heard from those speakers.
- Echo. With nobody talking, WebRTC AEC3 dropped the speaker in the microphone by 29 dB. Talking over the clip left the voice 36 dB above the leftover speaker. Barge-in is on. Delay used is 120 ms.
- Face idle. The panel showed a face with a closed mouth, not the text console.
- Camera. A new 640×480 JPEG from `/dev/video0` shows the desk, the panel with that face, and a person. It is not a black frame. The live talk loop does not send that picture. Sight stays a separate check.
- Talk. Spoken turns produced short replies, Chatterbox audio, and playback. Replies included “Of course! Let me tell you a spooky tale.” The audio, the replies, and the mouth moving with the voice were confirmed in person.
- Stay up. After those turns, Nemotron still answered HTTP 200 on port 8000, and both the `vllm` and `chatterbox` containers were up.
