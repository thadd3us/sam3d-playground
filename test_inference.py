"""End-to-end smoke test: load SAM 3, segment a phrase out of a sample image.

Reads HF token from $HF_TOKEN, $HUGGING_FACE_HUB_TOKEN, or ~/.config/sam3-token.
Picks the best device available (MPS on Apple Silicon, CUDA, then CPU).
"""

import functools
import os
import sys
import time
from pathlib import Path

print = functools.partial(print, flush=True)


def load_hf_token() -> str | None:
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(var):
            return os.environ[var]
    token_file = Path.home() / ".config" / "sam3-token"
    if token_file.exists():
        return token_file.read_text().strip()
    return None


def main():
    token = load_hf_token()
    if not token:
        print("ERROR: no HF token. Set $HF_TOKEN or write ~/.config/sam3-token")
        sys.exit(2)
    os.environ["HF_TOKEN"] = token
    os.environ["HUGGING_FACE_HUB_TOKEN"] = token

    import torch
    # CPU only for the prototype: SAM 3's inference path has many CUDA-only
    # assumptions that would need MPS-equivalent ports. CPU works everywhere.
    device = "cpu"
    print(f"device: {device}  (mps available: {torch.backends.mps.is_available()})")

    from PIL import Image
    import sam3
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    sam3_root = Path(sam3.__file__).resolve().parent.parent
    image_path = sam3_root / "assets" / "images" / "test_image.jpg"
    prompt = sys.argv[1] if len(sys.argv) > 1 else "shoe"
    print(f"image: {image_path}")
    print(f"prompt: {prompt!r}")

    t0 = time.perf_counter()
    # Let sam3 locate its BPE vocab via pkg_resources.
    model = build_sam3_image_model(device=device)
    print(f"model loaded in {time.perf_counter() - t0:.1f}s")

    image = Image.open(image_path).convert("RGB")
    processor = Sam3Processor(model, confidence_threshold=0.5)

    t0 = time.perf_counter()
    state = processor.set_image(image)
    state = processor.set_text_prompt(state=state, prompt=prompt)
    print(f"inference in {time.perf_counter() - t0:.1f}s")

    masks = state["masks"]
    boxes = state["boxes"]
    scores = state["scores"]
    print(f"detected {len(scores)} instance(s)")
    print(f"  scores: {[float(s) for s in scores]}")
    print(f"  boxes shape: {tuple(boxes.shape) if hasattr(boxes, 'shape') else type(boxes)}")
    print(f"  masks shape: {tuple(masks.shape) if hasattr(masks, 'shape') else type(masks)}")


if __name__ == "__main__":
    main()
