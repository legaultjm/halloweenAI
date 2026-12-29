# Halloween porch AI spec

A Jetson on the porch sees a person, notices what they are wearing, talks with them in a character voice, and plays a face on a 7 inch monitor.

The working voice and Nemotron Omni loop is saved in `snapshots/2026-10-21-omni-voice/`. `RESTORE.md` there is how to put it back.

## Hardware

- Board: Jetson Orin Nano Engineering Reference Developer Kit Super (P3767-0005 on the P3768 carrier), NVMe root.
- Image: JetPack 6.2.2, Jetson Linux 36.5.0, Ubuntu 22.04.5, CUDA 12.6. Stay on this image. JetPack 7.2.1 reflashes the disk to Ubuntu 24.04 and CUDA 13.
- Monitor: 7 inch, 800×480. The carrier video output is DisplayPort. An HDMI panel needs a DisplayPort-to-HDMI adapter. The monitor uses its own power brick when it needs more than the Jetson USB port can supply.
- The panel is on connector DP-1. Its preferred mode is 800×480, and that is the mode in use. Higher modes are advertised and are not selected. There is no desktop. `nvidia-drm` has to be loaded or the port stays dark; it is loaded at boot from `/etc/modules-load.d/halloween-display.conf`. The picture on the panel today is the text console. The face program replaces that console later.
- The 40-pin header is not used for the face. There is no LED matrix in this design.
- Camera: Innomaker U20CAM-1080p-WDR, `/dev/video0`, on the USB 2 hub with the microphone and speakers. The camera is mounted upside down, so each frame is rotated 180 degrees before it is saved. Frames are 1280×720 MJPEG, one every 2 seconds while the porch is running. The upright stills are in `captures/` on the Jetson (`latest.jpg` and about three minutes of `frame-*.jpg`). The kernel camera driver cannot start this camera, so `porch_grab` reads it directly at two frames a second. `logs/vision.log` records each snap, each DeepInfra call, and the text that comes back. `logs/prompts.log` records the system prompt, the recent lines, and Pete's reply for every call to Artemis. `/dev/video1` is the camera's second node and is not used. USB autosuspend is off for this camera (`/etc/udev/rules.d/99-innomaker-awake.rules`). If the camera has been suspended, the first stream start fails with a protocol error and no picture is returned.
- A visit is a session. It opens on the first picture where a person fills about a fifth of the frame. That size is a child at the porch. The next child can open a new visit on the very next picture. Pete speaks a short invite as soon as the session opens. While the person is still that large, each new picture goes to DeepInfra, and that description is in the next thing he says. Standing still does not end the visit. When that person leaves the picture, about 4 seconds later, Pete says goodbye and the visit ends. A sentence that says they are walking away is not required. The person being gone is the signal.
- Microphone: CMTECK, found by name. After this boot it is ALSA card 1. Capture is set to 100%. A voice beside the porch counts; the trigger is capped so a loud startup sample cannot force a shout.
- Speakers: USB AUDIO (Tenx), found by name. After this boot it is ALSA card 0. Playback is set to 100%. Before it reaches the speaker, a light cut under 90 Hz and a 7 dB notch at 320 Hz take out the enclosure resonance.

## Memory

The Nano has 8GB, shared by the CPU and GPU. The face must stay small so speech still fits.

- No desktop, no window manager, and no GNOME session. A desktop would cost about a gigabyte for a picture.
- The face program is Python and draws straight to the display. A browser is not used.
- `llama-server.service` (local Qwen2.5-VL-7B on port 8080) uses about 6.6GB and was taking the GPU memory. Its binary is parked at `llama-server.real` and the service currently runs `sleep infinity`, so the Orin GPU is free for speech-to-text. Restore the real binary and restart the service when that model is needed again. `sudo systemctl stop llama-server` still needs a password after a reboot.

## What runs where

- Jetson: camera capture, the person check, CMTECK microphone, USB speakers, echo cancellation, the barge-in cut, Moonshine speech-to-text on the Orin GPU, and the 800×480 face.
- House PC (RTX 5090, Ubuntu under WSL): Artemis-31B v1.2 Q5_K_M writes Pete's lines on port 8000, with thinking off. The saved Nemotron Omni container is stopped, not removed. `snapshots/2026-10-21-omni-voice/RESTORE.md` starts it again.
- House PC: Chatterbox-Turbo on port 8001 generates the character voice from `voices/dracula.wav`. That container and clip stay as they were.
- The Jetson plays that audio. When the echo measurement passes, it cuts playback itself if the visitor talks over the character. When the measurement fails, the microphone stays closed while the reply plays and for a short tail after the speaker buffer drains.
- DeepInfra is not the talker. While a session is open, the porch sends the latest upright JPEG to `Qwen/Qwen3-VL-30B-A3B-Instruct` at `https://api.deepinfra.com/v1/openai/chat/completions`. The first snap goes out as the invite starts. While the person is still close, each new picture is sent as soon as the previous answer is back, so as often as every 2 seconds. Nothing is sent when nobody is close. The key is `DEEPINFRA_API_KEY` in `.env` on the Jetson. It stays out of git and out of the log. Artemis still only sees words. The sight sentence is pasted into his system prompt at the moment he is called. Speech does not wait for a snap that is still in flight.

## Voice

- Two roasters share the voice, the face, and the session. `ROASTER` at the top of `porch_talk.py` picks one. `pete` is the intellectually deep roast: the joke is an insight about what the costume claims, not a gag. `g` is G rated Pete, and that is the one running. G rated Pete is the same pumpkin and just as willing to roast a costume, but the joke is for kids ages 5 to 13: silly, specific to the hat or the cape or the tail, and easy to repeat. No jobs, bills, dating, or grown-up sarcasm.
- The saved voice clip is `voices/dracula.wav`, 12 seconds of Peter John Keeble, from Nottingham, reading chapter 2 of Dracula (LibriVox, public domain). Chatterbox uses that file on every line. The character is Pete the Pumpkin, a carved pumpkin at a never-ending party in purgatory. When a session opens he invites them at once, from a short line, without waiting on a picture. The latest costume sentence is in the prompt whenever he is asked to speak. If nobody talks after the invite, he roasts that costume once for the session. The roast stays G-rated. He keeps a conversation going. Quiet speech is raised before it is transcribed. Each line measures its own echo for the first 300 milliseconds. The cut only happens when the cancelled microphone stays at least three times that loud, and at least 900, for about a second. A shout or one short sentence does not stop him. His own speaker does not stop him. A laugh on his face happens only while the voice is laughing, and it stops when that sound stops. He does not recycle a welcome line. He does not claim to be Dracula, a vampire, or a count. The audio is not pitch-shifted or time-stretched. The USB speaker volume is at maximum, which is the top of its knob. Playback is then lifted about 6 dB and soft-limited so the voice is louder without a hard clip. A supplied recording, longer than 5 seconds, replaces that clip.
- A session opening is the only unsolicited hello. After that he speaks as himself. He notices the visitor and does not repeat them. He is charming, creepy, and funny, and he laughs only when something amuses him. He remembers the last few lines. Twenty seconds of quiet clears that memory, but it does not end the session and it does not drop the costume sentence. Leaving the porch does both.
- Moonshine Base runs on the Orin GPU and transcribes the microphone clip. Artemis only sees those words. Chatterbox speaks them.

## Face

While the talk loop runs, the carved pumpkin from `pumpkin-face/templates/pumpkin.json` is drawn fullscreen at 800×480 on DP-1. Pygame cannot open that panel through KMS, so the face is a client of the Weston compositor already installed on the Jetson, using its software renderer and no desktop shell panel. The talk loop does not draw the old orange circle. Moods, listening, thinking, laugh, and anger arrive as UDP from the talk loop. The mouth follows the audio that is playing and closes when that sound stops or someone interrupts. A laugh waits for the laugh in that same line, so the jaw does not pump while the voice is still being made. There is no GNOME and no browser. A later witch is another template file and the same messages. No PNG sequences are played.
