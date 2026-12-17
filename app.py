"""Gradio demo for FieldEye: soil / crop / weed segmentation with the hybrid CNN-Transformer.

    CKPT=outputs/hybrid_best.pt python app.py

Environment variables: CKPT (path of the checkpoint, default outputs/hybrid_best.pt),
SHARE=1 (also create a temporary public link, useful from Colab).
"""
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import gradio as gr
from PIL import Image

from model import HybridSeg, PALETTE, MEAN, STD, CLASS_NAMES

CKPT = os.environ.get("CKPT", "outputs/hybrid_best.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TILE, STRIDE, DIV = 1024, 768, 16   # model validated on 1024x1024; 4 stride-2 stages -> sides must be multiples of 16
ALPHA = 0.45
EXAMPLES_DIR = Path(__file__).parent / "examples"

_model = None
def get_model():
    global _model
    if _model is None:
        if not os.path.exists(CKPT):
            raise gr.Error(f"Checkpoint not found: {CKPT}. Put hybrid_best.pt in outputs/ or set the CKPT environment variable.")
        m = HybridSeg(use_transformer=True)
        m.load_state_dict(torch.load(CKPT, map_location=DEVICE))
        _model = m.to(DEVICE).eval()
    return _model

def _run(model, x):
    """x: 1x3xHxW with H, W multiples of 16 -> softmax probabilities 1x3xHxW."""
    with torch.no_grad(), torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
        return model(x).float().softmax(1)

def _positions(n):
    if n <= TILE: return [0]
    pos = list(range(0, n - TILE + 1, STRIDE))
    if pos[-1] != n - TILE: pos.append(n - TILE)
    return pos

def predict_mask(img: np.ndarray) -> np.ndarray:
    """img: HxWx3 uint8 -> HxW uint8 class map (0 soil, 1 crop, 2 weed), any size."""
    model = get_model()
    h, w = img.shape[:2]
    x = (img.astype(np.float32) / 255.0 - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    x = torch.from_numpy(x).permute(2, 0, 1)[None].to(DEVICE)
    # reflect-pad to a multiple of 16 (and to at least 16 so tiny images work)
    ph, pw = (-h) % DIV, (-w) % DIV
    mode = "reflect" if h > 1 and w > 1 and ph < h and pw < w else "replicate"
    x = F.pad(x, (0, pw, 0, ph), mode=mode)
    H, W = x.shape[-2:]
    if H <= TILE and W <= TILE:
        probs = _run(model, x)
    else:  # tile with overlap, average probabilities
        probs = torch.zeros(1, 3, H, W, device=DEVICE); cnt = torch.zeros(1, 1, H, W, device=DEVICE)
        for y0 in _positions(H):
            for x0 in _positions(W):
                th, tw = min(TILE, H - y0), min(TILE, W - x0)
                probs[..., y0:y0 + th, x0:x0 + tw] += _run(model, x[..., y0:y0 + th, x0:x0 + tw])
                cnt[..., y0:y0 + th, x0:x0 + tw] += 1
        probs /= cnt
    return probs.argmax(1)[0, :h, :w].cpu().numpy().astype(np.uint8)

def segment(image):
    if image is None: raise gr.Error("Upload a field image.")
    img = np.array(Image.fromarray(image).convert("RGB"))
    pred = predict_mask(img)
    mask = PALETTE[pred]
    overlay = ((1 - ALPHA) * img + ALPHA * mask).astype(np.uint8)
    share = [100.0 * (pred == c).sum() / pred.size for c in range(3)]
    plants = share[1] + share[2]
    summary = (f"Weed coverage: {share[2]:.2f} % of the image\n"
               f"Crop coverage: {share[1]:.2f} %   |   Soil: {share[0]:.2f} %\n"
               + (f"Weeds are {100 * share[2] / plants:.1f} % of the vegetation" if plants > 0 else "No vegetation detected"))
    return mask, overlay, summary

examples = sorted(str(p) for p in EXAMPLES_DIR.glob("*.png")) if EXAMPLES_DIR.exists() else None
kwargs = dict(
    fn=segment,
    inputs=gr.Image(type="numpy", label="Field image"),
    outputs=[gr.Image(label="Segmentation mask (soil = brown, crop = green, weed = red)"),
             gr.Image(label="Overlay"),
             gr.Textbox(label="Coverage (share of pixels per class)", lines=3)],
    title="FieldEye: weed segmentation",
    description="Hybrid CNN-Transformer trained from scratch on PhenoBench. Upload a top-down field image or click an example. "
                "Any image size is accepted (padded to a multiple of 16; larger than 1024 px is tiled). "
                f"Running on {DEVICE.upper()}: a 1024 x 1024 image takes a few seconds on CPU.",
    examples=examples or None,
    cache_examples=False,
)
try:
    demo = gr.Interface(flagging_mode="never", **kwargs)       # Gradio 5 and later
except TypeError:
    demo = gr.Interface(allow_flagging="never", **kwargs)      # Gradio 4

if __name__ == "__main__":
    demo.launch(share=os.environ.get("SHARE", "0") == "1")
