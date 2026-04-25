"""FastAPI sidecar that runs SAM 3 segmentation on demand.

Endpoints:
    POST /segment  { image: data-url, prompt: string }
                  → { detected: int, scores: [float], elapsed_s: float,
                      overlay: data-url (PNG with mask shown over the image) }

Run:
    uv run uvicorn sidecar:app --host 127.0.0.1 --port 8765
"""

import base64
import functools
import io
import os
import re
import sys
import time
import warnings
from pathlib import Path

print = functools.partial(print, flush=True)

# SAM 3 + timm + setuptools each emit a noisy deprecation warning at import
# time; none are actionable for us. Silence the specific ones, keep everything
# else visible.
warnings.filterwarnings("ignore", message=r"pkg_resources is deprecated.*")
warnings.filterwarnings("ignore", message=r"CUDA is not available or torch_xla.*")
warnings.filterwarnings(
    "ignore",
    message=r"Importing from timm\.models\.layers is deprecated.*",
)


def load_hf_token() -> str | None:
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(var):
            return os.environ[var]
    token_file = Path.home() / ".config" / "sam3-token"
    if token_file.exists():
        return token_file.read_text().strip()
    return None


_token = load_hf_token()
if _token:
    os.environ["HF_TOKEN"] = _token
    os.environ["HUGGING_FACE_HUB_TOKEN"] = _token

import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Defer the heavy import until server boot — it's slow.
print("loading SAM 3 model (this takes a minute on first run)...", file=sys.stderr)
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

_t0 = time.perf_counter()
_model = build_sam3_image_model(device="cpu")
_processor = Sam3Processor(_model, confidence_threshold=0.5)
print(f"model loaded in {time.perf_counter() - _t0:.1f}s", file=sys.stderr)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tauri://localhost and http://localhost:1420 in dev
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)


class SegmentRequest(BaseModel):
    image: str  # data: URL
    prompt: str


_DATA_URL_RE = re.compile(r"^data:image/[a-z]+;base64,(.*)$", re.DOTALL)


def decode_data_url(data_url: str) -> Image.Image:
    m = _DATA_URL_RE.match(data_url)
    if not m:
        raise HTTPException(400, "invalid data: URL")
    return Image.open(io.BytesIO(base64.b64decode(m.group(1)))).convert("RGB")


def encode_png_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def overlay_masks(image: Image.Image, masks, scores) -> Image.Image:
    """Draw each mask in a different translucent color over the image."""
    rgba = image.convert("RGBA")
    if masks is None or len(masks) == 0:
        return rgba

    # masks may be a torch.Tensor of shape (N, H, W). Make it numpy bool.
    if hasattr(masks, "detach"):
        masks_np = masks.detach().cpu().numpy()
    else:
        masks_np = np.asarray(masks)
    if masks_np.ndim == 4:
        masks_np = masks_np.squeeze(1)
    masks_np = masks_np.astype(bool)

    # Distinct colors for up to ~20 instances.
    palette = np.array([
        [255, 86, 86], [86, 255, 86], [86, 144, 255], [255, 215, 86],
        [255, 86, 215], [86, 255, 215], [215, 86, 255], [255, 144, 86],
        [144, 255, 86], [86, 215, 255], [215, 255, 86], [86, 86, 255],
    ], dtype=np.uint8)

    base = np.array(rgba)  # (H, W, 4)
    out = base.copy()
    for i, m in enumerate(masks_np):
        if m.shape != base.shape[:2]:
            # SAM 3 may emit masks at the model's resolution; resize to image.
            mask_pil = Image.fromarray((m * 255).astype(np.uint8)).resize(
                (base.shape[1], base.shape[0]), Image.NEAREST,
            )
            m = np.array(mask_pil) > 127
        color = palette[i % len(palette)]
        alpha = 0.55
        out[m, :3] = (out[m, :3] * (1 - alpha) + color * alpha).astype(np.uint8)
    return Image.fromarray(out)


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/segment")
def segment(req: SegmentRequest):
    image = decode_data_url(req.image)
    t0 = time.perf_counter()
    state = _processor.set_image(image)
    state = _processor.set_text_prompt(state=state, prompt=req.prompt)
    elapsed = time.perf_counter() - t0

    masks = state.get("masks")
    boxes = state.get("boxes")
    scores = state.get("scores")
    n = 0
    if scores is not None:
        try:
            n = int(len(scores))
        except TypeError:
            n = int(scores.shape[0]) if hasattr(scores, "shape") else 0

    overlaid = overlay_masks(image, masks, scores)
    return {
        "detected": n,
        "scores": [float(s) for s in (scores if scores is not None else [])],
        "elapsed_s": elapsed,
        "overlay": encode_png_data_url(overlaid),
    }
