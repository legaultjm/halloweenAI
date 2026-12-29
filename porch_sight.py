"""See who is on the porch. Speech never waits on this module."""

import base64
import json
import os
import urllib.request
from pathlib import Path

import numpy as np

# A child at the porch is shorter than an adult in the same spot.
# About a fifth of the frame still means they are here. A person down the walk is smaller.
CLOSE_FRAC = 0.18
CONF = 0.30
IOU = 0.5
INPUT = 640
DEEPINFRA = "https://api.deepinfra.com/v1/openai/chat/completions"
VISION = "Qwen/Qwen3-VL-30B-A3B-Instruct"
ASK = (
    "Describe every person you see and what they are wearing. "
    "Two sentences. Do not guess a name. If nobody is there, say nobody is there."
)


def model_path():
    chosen = os.environ.get("PORCH_YOLO")
    if chosen:
        return Path(chosen)
    home = Path.home() / "models" / "yolov8n.onnx"
    if home.exists():
        return home
    return Path(__file__).resolve().parent / "models" / "yolov8n.onnx"


def setting(name, default=""):
    """Read a value from the environment, then from .env beside this file."""
    found = os.environ.get(name, "").strip()
    if found:
        return found
    path = Path(__file__).resolve().parent / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith(name + "="):
                return line.split("=", 1)[1].strip().strip('"').strip("'") or default
    return default


def api_key():
    return setting("DEEPINFRA_API_KEY")


def small_luma(image):
    return np.asarray(image.resize((160, 90)), dtype=np.int16).mean(axis=2)


def changed_fraction(previous, current, pixel=28):
    """Share of the frame that actually moved. A distant car is a small share."""
    if previous is None or current is None or previous.shape != current.shape:
        return 0.0
    changed = np.abs(current.astype(np.int16) - previous.astype(np.int16)) > pixel
    return float(np.mean(changed))


class People:
    """COCO person boxes from YOLOv8n. CPU only, so Moonshine keeps the GPU."""

    def __init__(self, path=None):
        import onnxruntime as ort

        chosen = Path(path) if path else model_path()
        self.session = ort.InferenceSession(str(chosen), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def look(self, image):
        width = image.width or 1
        height = image.height or 1
        boxes = self._boxes(image)
        if not boxes:
            return {"count": 0, "close": False, "frac": 0.0}
        frac = 0.0
        for box in boxes:
            frac = max(
                frac,
                (box[2] - box[0]) / width,
                (box[3] - box[1]) / height,
            )
        return {"count": len(boxes), "close": frac >= CLOSE_FRAC, "frac": frac}

    def _boxes(self, image):
        blob, scale, pad_x, pad_y = _letterbox(image)
        raw = self.session.run(None, {self.input_name: blob})[0]
        pred = np.squeeze(raw)
        if pred.ndim != 2:
            return []
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T
        class_scores = pred[:, 4:]
        person = class_scores[:, 0]
        keep = (class_scores.argmax(axis=1) == 0) & (person >= CONF)
        pred = pred[keep]
        scores = person[keep]
        if len(pred) == 0:
            return []
        boxes = _xyxy(pred[:, :4], scale, pad_x, pad_y, image.size)
        order = _nms(boxes, scores)
        return [boxes[i] for i in order]


def describe(jpeg):
    key = api_key()
    if not key:
        raise RuntimeError("DEEPINFRA_API_KEY is missing")
    body = {
        "model": VISION,
        "max_tokens": 160,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": ASK},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()},
                    },
                ],
            }
        ],
    }
    req = urllib.request.Request(
        DEEPINFRA,
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=25) as response:
        data = json.loads(response.read().decode())
    text = (data["choices"][0]["message"].get("content") or "").strip()
    if not text:
        raise RuntimeError("empty sight")
    return " ".join(text.split())


def _letterbox(image):
    width, height = image.size
    scale = min(INPUT / width, INPUT / height)
    resized = image.resize((max(1, int(round(width * scale))), max(1, int(round(height * scale)))))
    pad_x = (INPUT - resized.width) // 2
    pad_y = (INPUT - resized.height) // 2
    from PIL import Image

    canvas = Image.new("RGB", (INPUT, INPUT), (114, 114, 114))
    canvas.paste(resized, (pad_x, pad_y))
    blob = np.asarray(canvas).astype(np.float32) / 255.0
    blob = blob.transpose(2, 0, 1)[None]
    return blob, scale, pad_x, pad_y


def _xyxy(boxes, scale, pad_x, pad_y, size):
    width, height = size
    out = []
    for cx, cy, bw, bh in boxes:
        x1 = (cx - bw / 2 - pad_x) / scale
        y1 = (cy - bh / 2 - pad_y) / scale
        x2 = (cx + bw / 2 - pad_x) / scale
        y2 = (cy + bh / 2 - pad_y) / scale
        x1 = min(max(x1, 0), width)
        x2 = min(max(x2, 0), width)
        y1 = min(max(y1, 0), height)
        y2 = min(max(y2, 0), height)
        out.append((x1, y1, x2, y2))
    return out


def _nms(boxes, scores):
    order = scores.argsort()[::-1]
    keep = []
    while len(order):
        current = int(order[0])
        keep.append(current)
        if len(order) == 1:
            break
        rest = order[1:]
        chosen = boxes[current]
        ious = np.array([_iou(chosen, boxes[int(i)]) for i in rest])
        order = rest[ious < IOU]
    return keep


def _iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0
