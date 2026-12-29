# Halloween porch AI

The current spec is [SPEC.md](SPEC.md). This file is the earlier notes.

A porch presence on a Jetson Orin Nano Super. It sees people, notices what they are wearing, talks with them, and plays a face on a 7 inch monitor.

## Device

- Board: Jetson Orin Nano Engineering Reference Developer Kit Super (P3767-0005 on the P3768 carrier), NVMe root.
- Image: JetPack 6.2.2, Jetson Linux 36.5.0, Ubuntu 22.04.5, CUDA 12.6. Stay on this image. JetPack 7.2.1 is a full reflash to Ubuntu 24.04 and CUDA 13, and it would erase the disk.

## Where each job runs

The Nano has 8GB of shared memory. A local Qwen2.5-VL server already fills most of that, so the porch stack is split:

- On the Nano: microphone, speech recognition, a scary text-to-speech voice, the camera capture, and a fullscreen face on the 7 inch monitor.
- The face is the carrier's DisplayPort output, not the LED matrix and not the 40-pin header. No level shifter and no extra 5V 10A supply. A 7 inch HDMI panel needs a DisplayPort-to-HDMI adapter. The monitor uses its own power brick when it asks for more than the Jetson's USB port can give.
- The face uses the smallest display path that can show a picture. There is no desktop, no window manager, and no GNOME or other session. A Python program draws straight to the DisplayPort output. A browser is not used. A full desktop would cost about a gigabyte for a face that is only a picture, and that memory stays available for speech. The picture itself is a few megabytes even at 1080p.
- The face is 2D PNG frames at 800×480, 12 frames per second. Moods are short loops. Laughs and other reactions are one-shot animations that play once, then return to the current mood. Speech uses a few mouth pictures laid on the mood. Live lines use Kokoro. Set-piece lines are recorded ahead with Chatterbox and played back as audio files.
- Off the Nano: vision. Frames go to DeepInfra. The API token stays in an environment variable on the Jetson, never in git.
- `llama-server.service` (local Qwen2.5-VL on port 8080) stays stopped while this project is being built. It is `Restart=always`, so stop it with `sudo systemctl stop llama-server`. Start it again only for a live run, after this chat is done using the machine. `sudo systemctl start llama-server`.
