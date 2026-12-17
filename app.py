"""Gradio demo for FieldEye: soil / crop / weed segmentation with the hybrid CNN-Transformer.

    CKPT=outputs/hybrid_best.pt python app.py
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
import gradio as gr
from PIL import Image

from model import HybridSeg, PALETTE, MEAN, STD

CKPT = os.environ.get("CKPT", "outputs/hybrid_best.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TILE, STRIDE, DIV = 1024, 768, 16   # model validated on 1024x1024; 4 stride-2 stages -> sides must be multiples of 16
ALPHA = 0.45

_model = None
def get_model():
    global _model
    if _model is None:
        if not os.path.exists(CKPT):
            raise gr.Error(f"Checkpoint not found: {CKPT}. Set the CKPT environment variable.")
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
    weed = 100.0 * (pred == 2).sum() / pred.size
    return mask, overlay, f"{weed:.2f} %"

demo = gr.Interface(
    fn=segment,
    inputs=gr.Image(type="numpy", label="Field image"),
    outputs=[gr.Image(label="Segmentation mask (soil = brown, crop = green, weed = red)"),
             gr.Image(label="Overlay"),
             gr.Textbox(label="Weed coverage (weed pixels / all pixels)")],
    title="FieldEye: weed segmentation",
    description="Hybrid CNN-Transformer trained on PhenoBench. Any image size is accepted "
                "(padded to a multiple of 16; larger than 1024 px is tiled).",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
