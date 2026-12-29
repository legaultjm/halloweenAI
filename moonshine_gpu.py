"""Moonshine Base on the Orin GPU.

The Moonshine Python package ships a CPU-only runtime. These float models run
through the Jetson ONNX Runtime CUDA provider instead.
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path.home() / "models" / "moonshine-base"
EOS = 2
START = 1
LAYERS = 8
KV_HEADS = 8
DIM_KV = 52


class GpuEar:
    def __init__(self, root=ROOT):
        root = Path(root)
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.enc = ort.InferenceSession(str(root / "encoder_model.onnx"), providers=providers)
        self.dec = ort.InferenceSession(str(root / "decoder_model_merged.onnx"), providers=providers)
        self.provider = self.enc.get_providers()[0]
        if self.provider != "CUDAExecutionProvider":
            raise RuntimeError(f"Moonshine stayed on {self.enc.get_providers()}")
        self.tok = Tokenizer.from_file(str(root / "tokenizer.json"))

    def transcribe_file(self, path):
        import wave

        with wave.open(path, "rb") as handle:
            rate = handle.getframerate()
            channels = handle.getnchannels()
            frames = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)
        if channels > 1:
            frames = frames.reshape(-1, channels).mean(axis=1)
        return self.transcribe(frames, rate)

    def transcribe(self, samples, sample_rate):
        audio = np.asarray(samples, dtype=np.float32)
        if audio.size == 0:
            return ""
        peak = float(np.max(np.abs(audio)))
        if peak > 2:
            audio = audio / 32768.0
        if sample_rate != 16000:
            dest = max(1, int(len(audio) * 16000 / sample_rate))
            audio = np.interp(
                np.linspace(0, len(audio) - 1, dest),
                np.arange(len(audio)),
                audio,
            ).astype(np.float32)
        hidden = self.enc.run(None, {"input_values": audio.reshape(1, -1)})[0]
        ids = self._decode(hidden, len(audio))
        text = self.tok.decode(ids, skip_special_tokens=True)
        return " ".join(text.split())

    def _decode(self, hidden, samples):
        batch = hidden.shape[0]
        past = {
            f"past_key_values.{layer}.{module}.{kv}": np.zeros(
                (batch, KV_HEADS, 0, DIM_KV), dtype=np.float32
            )
            for layer in range(LAYERS)
            for module in ("decoder", "encoder")
            for kv in ("key", "value")
        }
        generated = np.array([[START]] * batch, dtype=np.int64)
        limit = min(int(samples / 16000 * 6) + 4, 128)
        for step in range(max(1, limit)):
            use_cache = step > 0
            outputs = self.dec.run(
                None,
                {
                    "input_ids": generated[:, -1:],
                    "encoder_hidden_states": hidden,
                    "use_cache_branch": np.array([use_cache], dtype=np.bool_),
                    **past,
                },
            )
            logits, present = outputs[0], outputs[1:]
            nxt = logits[:, -1].argmax(axis=-1).astype(np.int64).reshape(batch, 1)
            for key, value in zip(past, present):
                if not use_cache or "decoder" in key:
                    past[key] = value
            generated = np.concatenate([generated, nxt], axis=-1)
            if (nxt == EOS).all():
                break
        return [int(token) for token in generated[0, 1:] if int(token) != EOS]
