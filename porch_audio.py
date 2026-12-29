"""Microphone, speakers, echo cancellation, and the 800x480 face on the Jetson."""

import json
import mmap
import os
import subprocess
import threading
import time
import wave
from pathlib import Path

import numpy as np

SR = 48000
FRAME = SR // 100  # 10 ms
MIC_CARD = 3
SPK_CARD = 2
RESULT_PATH = Path(__file__).resolve().parent / "aec_result.json"


def sh(args):
    return subprocess.run(args, check=False, capture_output=True, text=True)


def alsa_card(name):
    root = Path("/proc/asound")
    if not root.exists():
        return None
    for entry in sorted(root.glob("card[0-9]*")):
        ident = (entry / "id").read_text().strip()
        if ident == name:
            return int(entry.name.removeprefix("card"))
    return None


def ensure_mic_boost():
    """CMTECK capture at maximum. The card number changes when USB devices move."""
    card = alsa_card("CMTECK")
    if card is None:
        print("CMTECK mic card not found", flush=True)
        return
    sh(["amixer", "-c", str(card), "sset", "Mic", "100%"])
    print(f"MIC_CARD {card} 100%", flush=True)


def ensure_speaker():
    """USB speaker playback at maximum."""
    card = alsa_card("AUDIO")
    if card is None:
        print("USB speaker card not found", flush=True)
        return
    sh(["amixer", "-c", str(card), "sset", "PCM", "100%"])
    print(f"SPK_CARD {card} 100%", flush=True)


def sound_devices():
    import sounddevice as sd

    mic = spk = None
    for index, dev in enumerate(sd.query_devices()):
        name = dev["name"]
        if dev["max_input_channels"] > 0 and "CMTECK" in name and mic is None:
            mic = index
        if dev["max_output_channels"] > 0 and "USB" in name and "AUDIO" in name and spk is None:
            spk = index
    if mic is None or spk is None:
        names = [d["name"] for d in sd.query_devices()]
        raise RuntimeError(f"mic={mic} spk={spk} devices={names}")
    return mic, spk


def to_mono(block):
    samples = np.asarray(block, dtype=np.int16)
    if samples.ndim == 2:
        samples = samples.mean(axis=1).astype(np.int16)
    return samples


def rms(samples):
    if len(samples) == 0:
        return 0.0
    values = samples.astype(np.float64)
    return float(np.sqrt(np.mean(values * values)))


def make_canceller(sample_rate, delay_ms):
    from pywebrtc_audio import AudioProcessor

    try:
        return AudioProcessor(
            sample_rate=sample_rate,
            echo_cancellation=True,
            noise_suppression=False,
            auto_gain_control=False,
            stream_delay_ms=int(delay_ms),
        )
    except TypeError:
        proc = AudioProcessor(sample_rate=sample_rate)
        if hasattr(proc, "echo_cancellation"):
            proc.echo_cancellation = True
        return proc


def aec_rate():
    for rate in (SR, 16000):
        try:
            make_canceller(rate, 0)
            return rate
        except Exception as exc:
            print(f"AEC rate {rate} unavailable: {exc}", flush=True)
    raise RuntimeError("WebRTC AEC3 did not start")


def resample_i16(samples, src_rate, dst_rate):
    if src_rate == dst_rate or len(samples) == 0:
        return samples.astype(np.int16)
    src = samples.astype(np.float32)
    dst_len = int(round(len(src) * dst_rate / src_rate))
    dst_x = np.linspace(0, len(src) - 1, dst_len)
    return np.interp(dst_x, np.arange(len(src)), src).astype(np.int16)


class LiveCanceller:
    """One AEC3 instance so the filter can adapt across frames."""

    def __init__(self, sample_rate, delay_ms):
        self.sample_rate = sample_rate
        self.delay_ms = delay_ms
        self.frame = sample_rate // 100
        self.proc = make_canceller(sample_rate, delay_ms)
        self.pending_near = np.zeros(0, dtype=np.int16)
        self.pending_far = np.zeros(0, dtype=np.int16)

    def feed(self, near, far):
        self.pending_near = np.concatenate([self.pending_near, near.astype(np.int16)])
        self.pending_far = np.concatenate([self.pending_far, far.astype(np.int16)])
        count = min(len(self.pending_near), len(self.pending_far))
        count -= count % self.frame
        if count <= 0:
            return np.zeros(0, dtype=np.int16)
        out = []
        for start in range(0, count, self.frame):
            clean = self.proc.process(
                self.pending_near[start : start + self.frame],
                self.pending_far[start : start + self.frame],
            )
            out.append(np.asarray(clean, dtype=np.int16).reshape(-1)[: self.frame])
        self.pending_near = self.pending_near[count:]
        self.pending_far = self.pending_far[count:]
        return np.concatenate(out) if out else np.zeros(0, dtype=np.int16)


def cancel(near, far, sample_rate, delay_ms):
    """Return cleaned near audio. near and far are mono int16 at sample_rate."""
    proc = make_canceller(sample_rate, delay_ms)
    frame = sample_rate // 100
    delay = int(sample_rate * delay_ms / 1000)
    far_aligned = np.zeros(len(near), dtype=np.int16)
    if delay < len(far):
        usable = min(len(far) - delay, len(near))
        # delay is applied by the processor via stream_delay_ms; also shift the
        # reference so a wrong hint still lines up with what was written.
        far_aligned[:usable] = far[:usable]
    out = np.zeros(len(near), dtype=np.int16)
    for start in range(0, len(near) - frame + 1, frame):
        clean = proc.process(near[start : start + frame], far_aligned[start : start + frame])
        out[start : start + frame] = np.asarray(clean, dtype=np.int16).reshape(-1)[:frame]
    return out


def best_erle(near_48k, far_48k):
    """Sweep delay and a small clock stretch. Returns db, delay_ms, rate, clean_48k."""
    rate = aec_rate()
    best = {"db": -999.0, "delay_ms": 0, "stretch": 1.0}
    stretches = (1.0, 0.998, 1.002)
    for stretch in stretches:
        far = far_48k
        if stretch != 1.0:
            far = resample_i16(far_48k, int(SR * stretch), SR)
        near_r = resample_i16(near_48k, SR, rate)
        far_r = resample_i16(far, SR, rate)
        limit = min(len(near_r), len(far_r))
        near_r = near_r[:limit]
        far_r = far_r[:limit]
        for delay_ms in range(0, 250, 10):
            cleaned = cancel(near_r, far_r, rate, delay_ms)
            delay = int(rate * delay_ms / 1000)
            active = np.zeros(limit, dtype=bool)
            if delay < limit:
                region = np.abs(far_r[: limit - delay]) > 400
                active[delay : delay + len(region)] = region
            if int(active.sum()) < rate // 2:
                continue
            db = 20.0 * np.log10((rms(near_r[active]) + 1.0) / (rms(cleaned[active]) + 1.0))
            if db > best["db"]:
                best = {"db": float(db), "delay_ms": delay_ms, "stretch": stretch, "rate": rate}
    return best


def load_result():
    if RESULT_PATH.exists():
        return json.loads(RESULT_PATH.read_text())
    return {"barge_in": False, "erle_db": None, "delay_ms": 60, "stretch": 1.0}


def save_result(payload):
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean = json.loads(json.dumps(payload, default=lambda value: value.item() if hasattr(value, "item") else value))
    RESULT_PATH.write_text(json.dumps(clean, indent=2) + "\n")


class Face:
    def __init__(self):
        self.w = 800
        self.h = 480
        self.bpp = 32
        self.stride = 800 * 4
        self.mouth = 8
        self.lock = threading.Lock()
        self.fd = None
        self.mm = None
        self._read_geometry()
        self._unbind_console()
        self.fd = os.open("/dev/fb0", os.O_RDWR)
        self.mm = mmap.mmap(self.fd, self.stride * self.h)
        self.draw()

    def _read_geometry(self):
        base = Path("/sys/class/graphics/fb0")
        self.bpp = int((base / "bits_per_pixel").read_text().strip())
        virt = (base / "virtual_size").read_text().strip().split(",")
        self.w, self.h = int(virt[0]), int(virt[1])
        self.stride = int((base / "stride").read_text().strip())

    def _unbind_console(self):
        root = Path("/sys/class/vtconsole")
        if not root.exists():
            return
        for entry in root.iterdir():
            name = (entry / "name").read_text(errors="replace")
            if "frame buffer" not in name:
                continue
            sh(["sudo", "-n", "sh", "-c", f"echo 0 > {entry / 'bind'}"])

    def set_mouth(self, level):
        # level is rms of the samples currently going to the speaker.
        opening = int(max(6, min(70, level / 80)))
        with self.lock:
            self.mouth = opening
        self.draw()

    def close(self):
        self.set_mouth(0)

    def draw(self):
        if self.mm is None or self.bpp != 32:
            return
        frame = np.zeros((self.h, self.stride // 4, 4), dtype=np.uint8)
        cy, cx = self.h // 2, self.w // 2
        yy, xx = np.ogrid[: self.h, : self.w]
        body = ((yy - cy) / 150) ** 2 + ((xx - cx) / 170) ** 2 <= 1
        frame[: self.h, : self.w, 0][body] = 20
        frame[: self.h, : self.w, 1][body] = 90
        frame[: self.h, : self.w, 2][body] = 230
        for eye_x in (cx - 55, cx + 55):
            eye = (yy - (cy - 30)) ** 2 + (xx - eye_x) ** 2 <= 12 ** 2
            frame[: self.h, : self.w, :][eye] = (20, 20, 20, 0)
        with self.lock:
            mouth_h = self.mouth
        mouth = ((yy - (cy + 45)) / max(mouth_h, 1)) ** 2 + ((xx - cx) / 50) ** 2 <= 1
        mouth &= yy > cy + 20
        frame[: self.h, : self.w, :][mouth] = (10, 10, 10, 0)
        self.mm.seek(0)
        self.mm.write(frame.tobytes())


def _lfilter(samples, b, a):
    from scipy.signal import lfilter

    return lfilter(b, a, samples)


def _highpass(samples, freq, q=0.707):
    w = 2 * np.pi * freq / SR
    cw = np.cos(w)
    alpha = np.sin(w) / (2 * q)
    b = np.array([(1 + cw) / 2, -(1 + cw), (1 + cw) / 2])
    a = np.array([1 + alpha, -2 * cw, 1 - alpha])
    return _lfilter(samples, b, a)


def _notch(samples, freq, db, q=1.1):
    """Peaking cut. Option 2 from the enclosure test: -7 dB at 320 Hz."""
    amount = 10 ** (db / 40)
    w = 2 * np.pi * freq / SR
    cw, sw = np.cos(w), np.sin(w)
    alpha = sw / (2 * q)
    b = np.array([1 + alpha * amount, -2 * cw, 1 - alpha * amount])
    a = np.array([1 + alpha / amount, -2 * cw, 1 - alpha / amount])
    return _lfilter(samples, b, a)


def enclosure(samples):
    """Ease the box resonance, then make the voice louder without a hard clip.

    The USB speaker is already at its top step. After the notch, the wave is
    peak-normalized and lifted about 6 dB. A soft limit holds the peaks.
    """
    audio = np.asarray(samples, dtype=np.float64) / 32768.0
    audio = _notch(_highpass(audio, 90), 320, -7)
    top = float(np.max(np.abs(audio))) + 1e-9
    audio = audio / top * 0.95
    louder = audio * (10 ** (6 / 20))
    audio = np.tanh(louder / 0.95) * 0.95
    return np.clip(audio, -1, 1) * 32767


def play_ready(samples):
    return enclosure(samples).astype(np.int16)


class Duplex:
    """Mic and speaker streams kept open together."""

    def __init__(self):
        import sounddevice as sd

        self.sd = sd
        self.mic, self.spk = sound_devices()
        self.play_queue = np.zeros(0, dtype=np.int16)
        self.play_lock = threading.Lock()
        self.record = []
        self.record_lock = threading.Lock()
        self.recording = False
        self.ignore_mic_until = 0.0
        self.last_play_rms = 0.0
        self.far_history = np.zeros(SR, dtype=np.int16)
        self.streams_ok = False
        self.in_stream = None
        self.out_stream = None

    def start(self):
        block = 480
        self.in_stream = self.sd.InputStream(
            device=self.mic,
            samplerate=SR,
            channels=2,
            dtype="int16",
            blocksize=block,
            callback=self._in,
        )
        self.out_stream = self.sd.OutputStream(
            device=self.spk,
            samplerate=SR,
            channels=2,
            dtype="int16",
            blocksize=block,
            callback=self._out,
        )
        self.in_stream.start()
        self.out_stream.start()
        self.streams_ok = True

    def stop(self):
        for stream in (self.in_stream, self.out_stream):
            if stream is not None:
                stream.stop()
                stream.close()

    def _out(self, outdata, frames, _time, status):
        if status:
            print("speaker", status, flush=True)
        with self.play_lock:
            if len(self.play_queue) >= frames:
                mono = self.play_queue[:frames]
                self.play_queue = self.play_queue[frames:]
            else:
                mono = np.zeros(frames, dtype=np.int16)
                take = len(self.play_queue)
                if take:
                    mono[:take] = self.play_queue
                    self.play_queue = np.zeros(0, dtype=np.int16)
        self.last_play_rms = rms(mono)
        self.far_history = np.concatenate([self.far_history, mono])[-SR * 2 :]
        stereo = np.repeat(mono.reshape(-1, 1), 2, axis=1)
        outdata[:] = stereo

    def _in(self, indata, frames, _time, status):
        if status:
            print("mic", status, flush=True)
        if time.time() < self.ignore_mic_until or not self.recording:
            return
        with self.record_lock:
            self.record.append(to_mono(indata.copy()))

    def play(self, mono_i16):
        shaped = play_ready(mono_i16)
        with self.play_lock:
            self.play_queue = np.concatenate([self.play_queue, shaped])

    def stop_play(self):
        with self.play_lock:
            self.play_queue = np.zeros(0, dtype=np.int16)
        self.last_play_rms = 0.0
        with self.play_lock:
            self.play_queue = np.zeros(0, dtype=np.int16)
        self.last_play_rms = 0.0

    def playing(self):
        with self.play_lock:
            return len(self.play_queue) > 0

    def start_record(self):
        with self.record_lock:
            self.record = []
        self.recording = True

    def stop_record(self):
        self.recording = False
        with self.record_lock:
            if not self.record:
                return np.zeros(0, dtype=np.int16)
            return np.concatenate(self.record)

    def mute_tail(self, seconds=0.4):
        self.ignore_mic_until = time.time() + seconds


def wav_bytes_to_mono48(raw):
    path = Path("/tmp/porch-reply.wav")
    path.write_bytes(raw)
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        channels = handle.getnchannels()
        frames = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)
    if channels > 1:
        frames = frames.reshape(-1, channels).mean(axis=1).astype(np.int16)
    return resample_i16(frames, rate, SR)


def write_wav(path, samples, rate=SR):
    path = Path(path)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.astype(np.int16).tobytes())
